"""Block 1/2 — Unified Split-Aware Dataset & Stratified Subset Interface.

Provides consistent, leakage-free data access across train, validation, and test:
- Train split reads from materialized canonical Block 1 Parquet (data/processed/train/).
- Validation and test splits read on-demand from raw Defactify Parquet
  (data/defactify/data/) using canonical preprocessing (DEC-008, DEC-009).
- Never permanently materializes duplicate validation or test images.
- Preserves sample_idx, image_id, label_a, split, label_b, and generator_name
  in metadata (strictly isolated from model inputs unless explicitly requested).
- Supports configurable input resolutions: 128, 192, 224, 256 (applied
  deterministically via cv2.INTER_AREA after canonical 256x256 preprocessing).
- Supports reproducible stratified training subsets of 10%, 25%, 50%, 100%.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from .materializer import CANONICAL_SIZE, PREPROCESSING_VERSION, get_processed_train_dir
from .parquet_rows import group_shuffled_sampler, read_row_value
from .deduplicated_manifest import retained_sample_idxs, validate_dataset_entries
from .preprocessing import preprocess

SUPPORTED_SPLITS: Tuple[str, ...] = ("train", "validation", "test")
SUPPORTED_RESOLUTIONS: Tuple[int, ...] = (128, 192, 224, 256)
SUPPORTED_TRAIN_FRACTIONS: Tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0)

GENERATOR_NAMES: Dict[int, str] = {
    0: "Real",
    1: "SD2.1",
    2: "SDXL",
    3: "SD3",
    4: "DALL-E3",
    5: "Midjourney",
}

_PROJECT_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
_DEFAULT_RAW_DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "defactify", "data")

_SPLIT_PREFIXES: Dict[str, str] = {
    "train": "train-",
    "validation": "validation-",
    "test": "test-",
}


class _SplitIndexEntry:
    """Lightweight pointer to a single sample in Parquet storage."""

    __slots__ = (
        "file_idx",
        "rg_idx",
        "row_in_rg",
        "sample_idx",
        "image_id",
        "label_a",
        "label_b",
        "generator_name",
    )

    def __init__(
        self,
        file_idx: int,
        rg_idx: int,
        row_in_rg: int,
        sample_idx: int,
        image_id: str,
        label_a: int,
        label_b: Optional[int],
        generator_name: str,
    ) -> None:
        self.file_idx = file_idx
        self.rg_idx = rg_idx
        self.row_in_rg = row_in_rg
        self.sample_idx = sample_idx
        self.image_id = image_id
        self.label_a = label_a
        self.label_b = label_b
        self.generator_name = generator_name


def build_stratified_subset_indices(
    labels: Sequence[int],
    fraction: float,
    seed: int = 42,
    split: str = "train",
) -> List[int]:
    """Return deterministic, sorted, stratified subset indices for training.

    Args:
        labels: Sequence of binary class labels (0/1) for the full split.
        fraction: Target fraction in {0.1, 0.25, 0.5, 1.0}.
        seed: Random seed for reproducible stratified sampling.
        split: Split name; must be 'train' to prevent subsetting val/test as train.

    Returns:
        Sorted list of integer positions into the split.
    """
    if split != "train":
        raise ValueError(
            f"Stratified training subsets may only be constructed from 'train', got '{split}'."
        )
    if fraction not in SUPPORTED_TRAIN_FRACTIONS:
        raise ValueError(
            f"Unsupported train_fraction={fraction}. Must be one of {SUPPORTED_TRAIN_FRACTIONS}."
        )
    n_total = len(labels)
    if n_total == 0:
        raise ValueError("Cannot build subset from empty label sequence.")
    if fraction == 1.0:
        return list(range(n_total))

    y = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    selected_parts: List[np.ndarray] = []
    for cls_val in np.unique(y):
        cls_indices = np.flatnonzero(y == cls_val)
        perm = rng.permutation(cls_indices)
        n_take = int(round(len(cls_indices) * float(fraction)))
        if float(fraction) > 0.0 and len(cls_indices) > 0:
            n_take = max(1, min(len(cls_indices), n_take))
        selected_parts.append(perm[:n_take])
    selected_idx = np.concatenate(selected_parts) if selected_parts else np.array([], dtype=np.int64)
    return sorted(int(i) for i in selected_idx)


def resize_canonical_uint8(arr_rgb: np.ndarray, resolution: int) -> np.ndarray:
    """Deterministically resize canonical 256x256 RGB uint8 image to target resolution."""
    if resolution not in SUPPORTED_RESOLUTIONS:
        raise ValueError(
            f"Unsupported resolution={resolution}. Must be one of {SUPPORTED_RESOLUTIONS}."
        )
    if arr_rgb.shape == (resolution, resolution, 3):
        return arr_rgb
    return cv2.resize(
        arr_rgb,
        (resolution, resolution),
        interpolation=cv2.INTER_AREA,
    )


class SplitImageDataset(Dataset):
    """Unified split-aware PyTorch Dataset for train, validation, and test.

    - Train uses materialized canonical Block 1 Parquet (`data/processed/train/`).
    - Validation and test use raw Defactify Parquet (`data/defactify/data/`) with
      on-demand canonical preprocessing (`src.data.preprocessing.preprocess`).
    - Resolution-specific resizing (`cv2.INTER_AREA`) is applied identically after
      canonical 256x256 preprocessing.
    """

    def __init__(
        self,
        split: str,
        resolution: int = 256,
        train_fraction: float = 1.0,
        subset_seed: int = 42,
        processed_train_dir: Optional[str] = None,
        raw_data_dir: Optional[str] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        return_metadata: bool = False,
        allowed_sample_idxs: Optional[Sequence[int]] = None,
    ) -> None:
        if split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. Must be one of {SUPPORTED_SPLITS}."
            )
        if resolution not in SUPPORTED_RESOLUTIONS:
            raise ValueError(
                f"Invalid resolution {resolution}. Must be one of {SUPPORTED_RESOLUTIONS}."
            )
        if split != "train" and train_fraction != 1.0:
            raise ValueError(
                f"train_fraction={train_fraction} is only valid for split='train', got split='{split}'."
            )
        if split == "train" and train_fraction not in SUPPORTED_TRAIN_FRACTIONS:
            raise ValueError(
                f"Invalid train_fraction={train_fraction}. Must be one of {SUPPORTED_TRAIN_FRACTIONS}."
            )

        self.split = split
        self.resolution = int(resolution)
        self.train_fraction = float(train_fraction)
        self.subset_seed = int(subset_seed)
        self.transform = transform
        self.return_metadata = return_metadata
        self.preprocessing_version = PREPROCESSING_VERSION

        self._raw_data_dir = raw_data_dir or _DEFAULT_RAW_DATA_DIR
        self._processed_train_dir = processed_train_dir or get_processed_train_dir()
        self._is_materialized = split == "train"

        if self._is_materialized:
            if not os.path.isdir(self._processed_train_dir):
                raise FileNotFoundError(
                    f"Processed training directory not found: {self._processed_train_dir}"
                )
            self._parquet_paths = sorted(
                glob.glob(os.path.join(self._processed_train_dir, "part-*.parquet"))
            )
            if not self._parquet_paths:
                raise FileNotFoundError(
                    f"No part-*.parquet files found in {self._processed_train_dir}"
                )
        else:
            if not os.path.isdir(self._raw_data_dir):
                raise FileNotFoundError(
                    f"Raw Defactify directory not found: {self._raw_data_dir}"
                )
            prefix = _SPLIT_PREFIXES[split]
            self._parquet_paths = sorted(
                glob.glob(os.path.join(self._raw_data_dir, f"{prefix}*.parquet"))
            )
            if not self._parquet_paths:
                raise FileNotFoundError(
                    f"No {prefix}*.parquet files found in {self._raw_data_dir}"
                )

        self._parquet_handles: Dict[int, pq.ParquetFile] = {}
        self._all_entries: List[_SplitIndexEntry] = []
        self._build_index()

        # Apply the active deduplicated manifest before any train-fraction sampling.
        retained_ids = retained_sample_idxs(split)
        if retained_ids is not None:
            if allowed_sample_idxs is not None:
                retained_ids.intersection_update(int(x) for x in allowed_sample_idxs)
            allowed_sample_idxs = retained_ids
        if allowed_sample_idxs is not None:
            allowed_set = {int(i) for i in allowed_sample_idxs}
            candidate_entries = [e for e in self._all_entries if e.sample_idx in allowed_set]
        else:
            candidate_entries = list(self._all_entries)

        validate_dataset_entries(
            split,
            candidate_entries,
            allowed_sample_idxs=allowed_sample_idxs,
            parquet_paths=self._parquet_paths,
            materialized=self._is_materialized,
        )

        # Stratified subsets are selected only from deduplicated train samples.
        if self.split == "train" and self.train_fraction < 1.0:
            all_labels = [e.label_a for e in candidate_entries]
            chosen = build_stratified_subset_indices(
                labels=all_labels,
                fraction=self.train_fraction,
                seed=self.subset_seed,
                split="train",
            )
            self._entries = [candidate_entries[i] for i in chosen]
        else:
            self._entries = candidate_entries

    def _get_parquet_file(self, file_idx: int) -> pq.ParquetFile:
        if not hasattr(self, "_parquet_handles") or self._parquet_handles is None:
            self._parquet_handles = {}
        if file_idx not in self._parquet_handles:
            self._parquet_handles[file_idx] = pq.ParquetFile(self._parquet_paths[file_idx])
        return self._parquet_handles[file_idx]

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_parquet_handles"] = {}
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._parquet_handles = {}

    def _load_train_label_b_column(self) -> Optional[List[int]]:
        """Read Label_B audit column from raw train Parquet without decoding images."""
        if not os.path.isdir(self._raw_data_dir):
            return None
        raw_train_paths = sorted(
            glob.glob(os.path.join(self._raw_data_dir, "train-*.parquet"))
        )
        if not raw_train_paths:
            return None
        label_b_all: List[int] = []
        for p in raw_train_paths:
            pf = pq.ParquetFile(p)
            for rg_idx in range(pf.metadata.num_row_groups):
                batch = pf.read_row_group(rg_idx, columns=["Label_B"])
                label_b_all.extend(int(x) for x in batch.column("Label_B").to_pylist())
        return label_b_all

    def _build_index(self) -> None:
        global_idx = 0
        if self._is_materialized:
            raw_label_b = self._load_train_label_b_column()
            for f_idx in range(len(self._parquet_paths)):
                pf = self._get_parquet_file(f_idx)
                for rg_idx in range(pf.metadata.num_row_groups):
                    batch = pf.read_row_group(rg_idx, columns=["label_a"])
                    labels = batch.column("label_a").to_pylist()
                    for row_in_rg, la in enumerate(labels):
                        lb = (
                            raw_label_b[global_idx]
                            if raw_label_b is not None and global_idx < len(raw_label_b)
                            else None
                        )
                        gen_name = GENERATOR_NAMES.get(lb, f"Gen_{lb}") if lb is not None else "Unknown"
                        self._all_entries.append(
                            _SplitIndexEntry(
                                file_idx=f_idx,
                                rg_idx=rg_idx,
                                row_in_rg=row_in_rg,
                                sample_idx=global_idx,
                                image_id=f"train_{global_idx:06d}",
                                label_a=int(la),
                                label_b=lb,
                                generator_name=gen_name,
                            )
                        )
                        global_idx += 1
        else:
            for f_idx in range(len(self._parquet_paths)):
                pf = self._get_parquet_file(f_idx)
                for rg_idx in range(pf.metadata.num_row_groups):
                    batch = pf.read_row_group(rg_idx, columns=["Label_A", "Label_B"])
                    la_col = batch.column("Label_A").to_pylist()
                    lb_col = batch.column("Label_B").to_pylist()
                    for row_in_rg, (la, lb) in enumerate(zip(la_col, lb_col)):
                        lb_int = int(lb)
                        self._all_entries.append(
                            _SplitIndexEntry(
                                file_idx=f_idx,
                                rg_idx=rg_idx,
                                row_in_rg=row_in_rg,
                                sample_idx=global_idx,
                                image_id=f"{self.split}_{global_idx:06d}",
                                label_a=int(la),
                                label_b=lb_int,
                                generator_name=GENERATOR_NAMES.get(lb_int, f"Gen_{lb_int}"),
                            )
                        )
                        global_idx += 1

    @property
    def sample_idxs(self) -> List[int]:
        return [e.sample_idx for e in self._entries]

    @property
    def image_ids(self) -> List[str]:
        return [e.image_id for e in self._entries]

    @property
    def labels(self) -> List[int]:
        return [e.label_a for e in self._entries]

    @property
    def label_bs(self) -> List[Optional[int]]:
        return [e.label_b for e in self._entries]

    @property
    def generator_names(self) -> List[str]:
        return [e.generator_name for e in self._entries]

    def get_metadata_records(self) -> List[Dict[str, Any]]:
        """Return lightweight metadata records for all active samples without decoding images."""
        return [
            {
                "sample_idx": e.sample_idx,
                "image_id": e.image_id,
                "label_a": e.label_a,
                "label_b": e.label_b if e.label_b is not None else -1,
                "generator_name": e.generator_name,
                "split": self.split,
            }
            for e in self._entries
        ]

    def __len__(self) -> int:
        return len(self._entries)

    def _load_canonical_rgb_uint8(self, entry: _SplitIndexEntry) -> np.ndarray:
        pf = self._get_parquet_file(entry.file_idx)
        if self._is_materialized:
            rgb_bytes = read_row_value(pf, entry.rg_idx, "image_rgb", entry.row_in_rg)
            arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(
                CANONICAL_SIZE, CANONICAL_SIZE, 3
            ).copy()
        else:
            img_struct = read_row_value(pf, entry.rg_idx, "Image", entry.row_in_rg)
            raw_bytes = img_struct["bytes"]
            pil_img = preprocess(raw_bytes)
            arr = np.array(pil_img, dtype=np.uint8, copy=True)
        return arr

    def __getitem__(
        self, idx: int
    ) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, Dict[str, Any]]]:
        entry = self._entries[idx]
        arr_uint8 = self._load_canonical_rgb_uint8(entry)
        arr_uint8 = resize_canonical_uint8(arr_uint8, self.resolution)

        tensor = torch.from_numpy(arr_uint8).permute(2, 0, 1).float() / 255.0
        if self.transform is not None:
            tensor = self.transform(tensor)

        if not self.return_metadata:
            return tensor, entry.label_a

        meta = {
            "sample_idx": entry.sample_idx,
            "image_id": entry.image_id,
            "label_a": entry.label_a,
            "label_b": entry.label_b if entry.label_b is not None else -1,
            "generator_name": entry.generator_name,
            "split": self.split,
        }
        return tensor, entry.label_a, meta


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: Optional[bool] = None,
    drop_last: bool = False,
) -> DataLoader:
    """Create a deterministic PyTorch DataLoader."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    sampler = group_shuffled_sampler(dataset) if shuffle else None
    generator = None
    if shuffle and sampler is None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle and sampler is None),
        sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        generator=generator,
        **({"persistent_workers": True, "prefetch_factor": 2} if num_workers > 0 else {}),
    )
