"""Block 2/3 — Frozen Pretrained MobileNetV3 Visual Feature Extractor (Branch B1).

Replaces CLIP with lightweight Torchvision MobileNetV3 backbones:
- Primary default: `mobilenet_v3_large` (`MobileNet_V3_Large_Weights.DEFAULT`), 960-dim
- Optional ablation: `mobilenet_v3_small` (`MobileNet_V3_Small_Weights.DEFAULT`), 576-dim

Design guarantees:
- Loads official Torchvision pretrained ImageNet weights.
- Removes/bypasses the classification head; extracts `avgpool(features(x)).flatten(1)`.
- Uses the official `weights.transforms()` directly (no manual approximation).
- Freezes all parameters (`requires_grad=False`), enforces `eval()` mode, and runs
  under `@torch.no_grad()` with deterministic output.
- Derives `feature_dim` dynamically from the selected backbone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

from .trainer import resolve_device

EXTRACTOR_VERSION: str = "mobilenetv3-v1"
SUPPORTED_BACKBONES: Tuple[str, ...] = ("mobilenet_v3_large", "mobilenet_v3_small")


def _get_backbone_spec(backbone_name: str):
    if backbone_name == "mobilenet_v3_large":
        weights = MobileNet_V3_Large_Weights.DEFAULT
        return mobilenet_v3_large, weights
    if backbone_name == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT
        return mobilenet_v3_small, weights
    raise ValueError(
        f"Unsupported backbone '{backbone_name}'. Must be one of: {list(SUPPORTED_BACKBONES)}"
    )


def _describe_transforms(transforms_obj: Any) -> Dict[str, Any]:
    """Extract serializable preprocessing metadata from Torchvision weights.transforms()."""
    return {
        "transform_repr": repr(transforms_obj),
        "crop_size": list(getattr(transforms_obj, "crop_size", [224])),
        "resize_size": list(getattr(transforms_obj, "resize_size", [232])),
        "mean": list(getattr(transforms_obj, "mean", [0.485, 0.456, 0.406])),
        "std": list(getattr(transforms_obj, "std", [0.229, 0.224, 0.225])),
        "interpolation": str(getattr(transforms_obj, "interpolation", "BILINEAR")),
    }


@dataclass
class FeatureExtractorConfig:
    """Serializable configuration for the frozen MobileNetV3 feature extractor."""

    backbone_name: Literal["mobilenet_v3_large", "mobilenet_v3_small"] = "mobilenet_v3_large"
    weights_id: str = ""
    feature_dim: int = 0
    extractor_version: str = EXTRACTOR_VERSION
    l2_normalize: bool = False
    preprocessing_config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _, weights = _get_backbone_spec(self.backbone_name)
        if not self.weights_id:
            self.weights_id = str(weights)
        if not self.preprocessing_config:
            self.preprocessing_config = _describe_transforms(weights.transforms())
        if self.feature_dim <= 0:
            self.feature_dim = 960 if self.backbone_name == "mobilenet_v3_large" else 576

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureExtractorConfig":
        return cls(**dict(data))


class MobileNetV3FeatureExtractor(nn.Module):
    """Frozen MobileNetV3 feature extractor producing [B, D] pooled embeddings."""

    def __init__(
        self,
        backbone_name: Literal["mobilenet_v3_large", "mobilenet_v3_small"] = "mobilenet_v3_large",
        config: Optional[FeatureExtractorConfig] = None,
        device: str = "auto",
        use_amp: bool = True,
        l2_normalize: bool = False,
    ) -> None:
        super().__init__()
        if config is not None:
            self.config = config
            backbone_name = config.backbone_name
        else:
            self.config = FeatureExtractorConfig(
                backbone_name=backbone_name,
                l2_normalize=l2_normalize,
            )

        self.device = resolve_device(device)
        self.amp_enabled = bool(use_amp and self.device.type == "cuda")

        builder, weights = _get_backbone_spec(backbone_name)
        full_model = builder(weights=weights)

        # Dynamically derive feature dimension from the conv-pool output before classifier
        in_features = int(full_model.classifier[0].in_features)
        self.config.feature_dim = in_features
        self.config.weights_id = str(weights)
        self.preprocess_transform = weights.transforms()
        self.config.preprocessing_config = _describe_transforms(self.preprocess_transform)

        # Keep only convolutional feature extractor + global average pooling; discard head
        self.features = full_model.features
        self.avgpool = full_model.avgpool

        self.to(self.device)
        self.freeze()

    @property
    def feature_dim(self) -> int:
        return self.config.feature_dim

    def freeze(self) -> None:
        """Force eval mode and disable gradients on all backbone parameters."""
        self.features.eval()
        self.avgpool.eval()
        for param in self.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True) -> "MobileNetV3FeatureExtractor":
        """Override train() to keep the frozen backbone permanently in eval mode."""
        super().train(False)
        self.features.eval()
        self.avgpool.eval()
        return self

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """Apply official Torchvision weight transforms to [B, 3, H, W] in [0, 1]."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected [B, 3, H, W] tensor, got {tuple(images.shape)}")
        return self.preprocess_transform(images.float())

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        """Extract deterministic [B, D] float32 pooled features from [B, 3, H, W] in [0, 1]."""
        self.features.eval()
        self.avgpool.eval()
        x = images.to(self.device, non_blocking=self.device.type == "cuda")
        x_prep = self.preprocess(x)

        with torch.amp.autocast(
            device_type=self.device.type, enabled=self.amp_enabled
        ):
            feat_map = self.features(x_prep)
            pooled = self.avgpool(feat_map).flatten(1)

        feats = pooled.float()
        if self.config.l2_normalize:
            feats = F.normalize(feats, p=2, dim=-1)
        return feats

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.extract(images)

    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
