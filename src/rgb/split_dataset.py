"""Split-aware RGB / RGB+PiD datasets for Block 3/4 experiments.

RGB is resized by SplitImageDataset from canonical 256px to target resolution;
PiD is then computed from that resized RGB tensor with the approved extractor.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from src.data.split_dataset import SplitImageDataset
from .branch_b_nqp import compute_pid_residual
from .input_contract import INPUT_CHANNELS, resolve_input_kind

# Kept as an import alias for downstream shape accounting; values are input kinds.
MODE_CHANNELS = INPUT_CHANNELS


class RGBSplitDataset(Dataset):
    """Split-aware RGB dataset with optional on-the-fly or cached PiD maps."""

    SUPPORTED_INPUTS = ("rgb", "rgb_pid")

    def __init__(
        self,
        split: str,
        mode: Optional[str] = None,
        resolution: int = 256,
        train_fraction: float = 1.0,
        subset_seed: int = 42,
        processed_train_dir: Optional[str] = None,
        raw_data_dir: Optional[str] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        stack_channels: bool = True,
        return_metadata: bool = True,
        allowed_sample_idxs: Optional[Sequence[int]] = None,
        input_kind: str = "rgb",
        pid_cache: Optional[Any] = None,
    ) -> None:
        if mode is not None:
            legacy_input = {"A": "rgb", "C": "rgb_pid"}.get(mode)
            if legacy_input is None:
                raise ValueError("Legacy RGB modes requiring Lab are not active; use input_kind='rgb' or 'rgb_pid'.")
            if input_kind != "rgb" and input_kind != legacy_input:
                raise ValueError("Conflicting mode and input_kind arguments.")
            input_kind = legacy_input
        self.input_kind = resolve_input_kind({"input": input_kind})
        self.resolution = int(resolution)
        self.stack_channels = stack_channels
        self.return_metadata = return_metadata
        self.in_channels = MODE_CHANNELS[self.input_kind]
        self.pid_cache = pid_cache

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

        if self.input_kind == "rgb_pid":
            pid_map = None
            if self.pid_cache is not None:
                pid_map = self.pid_cache.get(
                    int(meta["sample_idx"]), str(meta["image_id"]), int(label_a)
                )
            if pid_map is None:
                pid_map = compute_pid_residual(rgb, s=0.2, sample_id=meta["image_id"])
            tensors.append(pid_map)
            rep_dict["pid_map"] = pid_map

        output: Union[torch.Tensor, Dict[str, torch.Tensor]]
        if self.stack_channels:
            output = torch.cat(tensors, dim=0)
        else:
            output = rep_dict

        if not self.return_metadata:
            return output, label_a
        return output, label_a, meta
