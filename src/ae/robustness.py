"""Block 4 — Evaluation-Time Image Robustness Perturbations.

Applies deterministic evaluation-time perturbations in memory on [3, 256, 256]
[0, 1] tensors without modifying raw Defactify data or materializing perturbed
image datasets on disk:
- JPEG compression at configurable quality levels
- Downscale/upscale resizing
- Gaussian blur
- Mild additive Gaussian noise
"""

from __future__ import annotations

import io
from typing import Any, Callable, Dict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import gaussian_blur, to_tensor


def apply_jpeg_compression(tensor: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """Apply in-memory JPEG compression and decompression to [3, H, W] in [0, 1]."""
    if not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality must be in [1, 100], got {quality}.")
    arr = (tensor.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    decoded = Image.open(buf).convert("RGB")
    return to_tensor(decoded)


def apply_resize_perturbation(tensor: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
    """Downsample by `scale` and resize back to original HxW using bilinear interpolation."""
    if not (0.1 <= scale <= 1.0):
        raise ValueError(f"Scale must be in [0.1, 1.0], got {scale}.")
    _, h, w = tensor.shape
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    x = tensor.unsqueeze(0)
    down = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
    up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
    return up.squeeze(0).clamp(0.0, 1.0)


def apply_gaussian_blur(
    tensor: torch.Tensor, kernel_size: int = 5, sigma: float = 1.0
) -> torch.Tensor:
    """Apply deterministic Gaussian blur to [3, H, W] tensor."""
    return gaussian_blur(tensor, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma]).clamp(0.0, 1.0)


def apply_gaussian_noise(
    tensor: torch.Tensor, std: float = 0.02, seed: int = 42
) -> torch.Tensor:
    """Add deterministic zero-mean Gaussian noise clamped to [0, 1]."""
    gen = torch.Generator(device=tensor.device)
    gen.manual_seed(seed)
    noise = torch.randn(tensor.shape, generator=gen, dtype=tensor.dtype, device=tensor.device) * std
    return (tensor + noise).clamp(0.0, 1.0)


class PerturbedAEDataset(Dataset):
    """Wraps an AEDictAdapter dataset with an evaluation-time perturbation."""

    def __init__(
        self,
        base_dataset: Dataset,
        perturbation_fn: Callable[[torch.Tensor], torch.Tensor],
        perturbation_name: str,
    ) -> None:
        self.base_dataset = base_dataset
        self.perturbation_fn = perturbation_fn
        self.perturbation_name = perturbation_name

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = dict(self.base_dataset[idx])
        item["image"] = self.perturbation_fn(item["image"])
        item["perturbation"] = self.perturbation_name
        return item
