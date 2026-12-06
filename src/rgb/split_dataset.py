"""Split-Aware and Resolution-Aware RGB Dataset for Block 3/4 Multi-Experiment Pipeline.

Wraps `SplitImageDataset` to provide on-the-fly RGB representations across
train (materialized), validation (raw Parquet on-demand), and test (raw Parquet on-demand),
supporting configurable resolutions (128, 192, 224, 256) and stratified training subsets.

Modes (matching `RGBDataset`):
    "A" -> Original RGB only ([3, R, R])
    "B" -> Original RGB + Branch A Lab maps ([6, R, R])
    "C" -> Original RGB + Branch B PiD maps ([6, R, R])
    "D" -> Original RGB + Branch A Lab + Branch B PiD ([9, R, R])
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from src.data.split_dataset import SplitImageDataset
from .branch_a_lab import extract_branch_a_lab_maps
from .branch_b_nqp import compute_pid_residual

MODE_CHANNELS: Dict[str, int] = {
    "A": 3,
    "B": 6,
    "C": 6,
    "D": 9,
}


class RGBSplitDataset(Dataset):
    """Split-aware and resolution-aware RGB dataset computing Branch A/B on-the-fly."""

    SUPPORTED_MODES = ("A", "B", "C", "D")

    def __init__(
        self,
        split: str,
        mode: str = "A",
        resolution: int = 256,
        train_fraction: float = 1.0,
        subset_seed: int = 42,
        processed_train_dir: Optional[str] = None,
        raw_data_dir: Optional[str] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        stack_channels: bool = True,
        return_metadata: bool = True,
        allowed_sample_idxs: Optional[Sequence[int]] = None,
    ) -> None:
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported RGB mode '{mode}'. Choose from {self.SUPPORTED_MODES}.")

        self.mode = mode
        self.resolution = int(resolution)
        self.stack_channels = stack_channels
        self.return_metadata = return_metadata
        self.in_channels = MODE_CHANNELS[mode]

        self.base_dataset = SplitImageDataset(
            split=split,
            resolution=resolution,
            train_fraction=train_fraction,
            subset_seed=subset_seed,
            processed_train_dir=processed_train_dir,
            raw_data_dir=raw_data_dir,
            transform=transform,
            return_metadata=True,
            allowed_sample_idxs=allowed_sample_idxs,
        )

    @property
    def split(self) -> str:
        return self.base_dataset.split

    def get_metadata_records(self):
        return self.base_dataset.get_metadata_records()

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(
        self, idx: int
    ) -> Union[
        Tuple[Union[torch.Tensor, Dict[str, torch.Tensor]], int],
        Tuple[Union[torch.Tensor, Dict[str, torch.Tensor]], int, Dict[str, Any]],
    ]:
        rgb, label_a, meta = self.base_dataset[idx]
        tensors = [rgb]
        rep_dict: Dict[str, torch.Tensor] = {"rgb": rgb}

        if self.mode in ("B", "D"):
            lab_maps = extract_branch_a_lab_maps(rgb)
            tensors.append(lab_maps)
            rep_dict["lab_maps"] = lab_maps

        if self.mode in ("C", "D"):
            pid_map = compute_pid_residual(rgb, s=0.2, sample_id=meta["image_id"])
            tensors.append(pid_map)
            rep_dict["branch_b_map"] = pid_map
            rep_dict["pid_map"] = pid_map

        output: Union[torch.Tensor, Dict[str, torch.Tensor]]
        if self.stack_channels:
            output = torch.cat(tensors, dim=0)
        else:
            output = rep_dict

        if not self.return_metadata:
            return output, label_a
        return output, label_a, meta
