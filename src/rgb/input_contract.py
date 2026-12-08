"""Active RGB model-input contract: RGB-only or RGB followed by PiD residuals."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

INPUT_CHANNELS: Dict[str, int] = {"rgb": 3, "rgb_pid": 6}
CHANNEL_ORDERS: Dict[str, Tuple[str, ...]] = {
    "rgb": ("R", "G", "B"),
    "rgb_pid": ("R", "G", "B", "PiD_R", "PiD_G", "PiD_B"),
}


def resolve_input_kind(feature_representation: Dict[str, Any]) -> str:
    """Resolve an active input kind; accept historical RGB/PiD-only mode aliases."""
    kind = feature_representation.get("input")
    if kind is None:
        # Compatibility for old, non-Lab saved RGB configs only.
        legacy_mode = feature_representation.get("mode")
        kind = {"A": "rgb", "C": "rgb_pid"}.get(legacy_mode)
    if kind not in INPUT_CHANNELS:
        raise ValueError(
            f"Unsupported RGB input {kind!r}; active inputs are {tuple(INPUT_CHANNELS)}. "
            "Lab-dependent legacy modes are not supported."
        )
    declared = feature_representation.get("channel_order")
    if declared is not None and tuple(declared) != CHANNEL_ORDERS[kind]:
        raise ValueError(
            f"Invalid channel_order for {kind}: expected {CHANNEL_ORDERS[kind]}, got {tuple(declared)}"
        )
    return str(kind)


def validate_rgb_tensor(tensor: torch.Tensor, kind: str) -> None:
    """Validate CHW RGB / RGB+PiD channel layout without changing values."""
    if kind not in INPUT_CHANNELS:
        raise ValueError(f"Unsupported RGB input kind: {kind!r}")
    if tensor.ndim != 3 or tensor.shape[0] != INPUT_CHANNELS[kind]:
        raise ValueError(
            f"Expected {kind} tensor [C,H,W] with C={INPUT_CHANNELS[kind]}, got {tuple(tensor.shape)}"
        )
    if not tensor.is_floating_point():
        raise TypeError(f"RGB model input must be floating point, got {tensor.dtype}")
