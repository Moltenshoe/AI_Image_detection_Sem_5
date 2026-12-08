"""Legacy train-only RGBDataset adapter for the active RGB / RGB+PiD inputs.

All split identity, canonical preprocessing, resolution resizing and optional PiD
cache behavior are delegated to ``RGBSplitDataset``. Lab-dependent legacy modes
are rejected; Lab implementations remain available only as historical modules.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset

from .split_dataset import RGBSplitDataset


class RGBDataset(Dataset):
    """Backward-compatible train adapter exposing active RGB/PiD input choices."""

    SUPPORTED_MODES = ("A", "C")  # Historical aliases: RGB and RGB+PiD.

    def __init__(self, mode: str = "A", processed_train_dir: Optional[str] = None,
                 rgb_dir: Optional[str] = None, transform: Optional[Callable] = None,
                 stack_channels: bool = True, *, input_kind: Optional[str] = None,
                 resolution: int = 256, pid_cache: Optional[Any] = None) -> None:
        from .input_contract import resolve_input_kind
        if input_kind is None:
            if mode not in self.SUPPORTED_MODES:
                raise ValueError("Lab-dependent legacy RGB modes are not active; use mode='A' or 'C'.")
            input_kind = {"A": "rgb", "C": "rgb_pid"}[mode]
        self.input_kind = resolve_input_kind({"input": input_kind})
        self.mode = "A" if self.input_kind == "rgb" else "C"
        self.rgb_dir = rgb_dir  # Retained only so old callers fail soft; use pid_cache explicitly.
        self.processed_train_dir = processed_train_dir
        self.stack_channels = bool(stack_channels)
        self.dataset = RGBSplitDataset(
            split="train", input_kind=self.input_kind, resolution=resolution,
            processed_train_dir=processed_train_dir, transform=transform,
            stack_channels=stack_channels, return_metadata=True, pid_cache=pid_cache,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[Union[torch.Tensor, Dict[str, torch.Tensor]], int, Dict[str, Any]]:
        return self.dataset[idx]
