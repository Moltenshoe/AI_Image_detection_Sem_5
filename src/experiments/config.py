"""Phase 3 — Configuration-Driven Experiment Specification.

Defines `ExperimentConfig` with strict validation, deterministic compatibility
fingerprinting for checkpoints and feature caches, and JSON serialization.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from src.data.materializer import PREPROCESSING_VERSION
from src.data.split_dataset import SUPPORTED_RESOLUTIONS, SUPPORTED_TRAIN_FRACTIONS

SUPPORTED_PIPELINES: Tuple[str, ...] = ("forensic", "rgb", "hybrid", "ae")
SUPPORTED_VARIANTS: Tuple[str, ...] = ("small", "large", "default")
SUPPORTED_VALIDATION_PROTOCOLS: Tuple[str, ...] = (
    "standard_val",
    "ae_three_way_split",
)


@dataclass
class ExperimentConfig:
    """Complete, self-contained experiment specification."""

    experiment_id: str
    pipeline: Literal["forensic", "rgb", "hybrid", "ae"]
    resolution: int = 256
    train_fraction: float = 1.0
    feature_representation: Dict[str, Any] = field(default_factory=dict)
    model_architecture: str = "lightgbm"
    model_variant: str = "small"
    model_params: Dict[str, Any] = field(default_factory=dict)
    optimizer: Dict[str, Any] = field(
        default_factory=lambda: {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4}
    )
    scheduler: Dict[str, Any] = field(
        default_factory=lambda: {
            "name": "reduce_on_plateau",
            "factor": 0.5,
            "patience": 4,
            "min_lr": 1e-6,
        }
    )
    batch_size: int = 32
    max_epochs: int = 30
    early_stopping: Dict[str, Any] = field(
        default_factory=lambda: {"patience": 8, "min_delta": 1e-5, "monitor": "val_loss"}
    )
    seed: int = 42
    dataset_version: str = "defactify_v1"
    preprocessing_version: str = PREPROCESSING_VERSION
    validation_protocol: str = "standard_val"
    output_dir: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    use_amp: bool = True
    notes: str = ""
    group: str = "default"

    def __post_init__(self) -> None:
        if not self.experiment_id or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string.")
        if self.pipeline not in SUPPORTED_PIPELINES:
            raise ValueError(
                f"Unsupported pipeline '{self.pipeline}'. Must be one of {SUPPORTED_PIPELINES}."
            )
        if self.resolution not in SUPPORTED_RESOLUTIONS:
            raise ValueError(
                f"Unsupported resolution {self.resolution}. Must be one of {SUPPORTED_RESOLUTIONS}."
            )
        if float(self.train_fraction) not in SUPPORTED_TRAIN_FRACTIONS:
            raise ValueError(
                f"Unsupported train_fraction {self.train_fraction}. "
                f"Must be one of {SUPPORTED_TRAIN_FRACTIONS}."
            )
        if self.model_variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"Unsupported model_variant '{self.model_variant}'. Must be one of {SUPPORTED_VARIANTS}."
            )
        if self.validation_protocol not in SUPPORTED_VALIDATION_PROTOCOLS:
            raise ValueError(
                f"Unsupported validation_protocol '{self.validation_protocol}'. "
                f"Must be one of {SUPPORTED_VALIDATION_PROTOCOLS}."
            )
        if self.pipeline in ("ae", "hybrid") and self.validation_protocol != "ae_three_way_split":
            raise ValueError(
                "AE / Hybrid AE v2 pipelines must preserve 'ae_three_way_split' validation_protocol."
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}.")
        if self.max_epochs <= 0:
            raise ValueError(f"max_epochs must be > 0, got {self.max_epochs}.")

        if self.output_dir is None:
            self.output_dir = os.path.join("outputs", "experiments", self.experiment_id)
        if self.checkpoint_dir is None:
            self.checkpoint_dir = os.path.join(self.output_dir, "checkpoints")

    def feature_cache_key(self) -> str:
        """Deterministic hash identifying compatible feature caches."""
        payload = {
            "pipeline": self.pipeline,
            "resolution": self.resolution,
            "feature_representation": self.feature_representation,
            "dataset_version": self.dataset_version,
            "preprocessing_version": self.preprocessing_version,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def checkpoint_compatibility_key(self) -> str:
        """Deterministic hash identifying compatible model checkpoints."""
        payload = {
            "pipeline": self.pipeline,
            "resolution": self.resolution,
            "feature_representation": self.feature_representation,
            "model_architecture": self.model_architecture,
            "model_variant": self.model_variant,
            "model_params": self.model_params,
            "dataset_version": self.dataset_version,
            "preprocessing_version": self.preprocessing_version,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["feature_cache_key"] = self.feature_cache_key()
        d["checkpoint_compatibility_key"] = self.checkpoint_compatibility_key()
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        clean = dict(data)
        clean.pop("feature_cache_key", None)
        clean.pop("checkpoint_compatibility_key", None)
        return cls(**clean)

    def save(self, path: Optional[str] = None) -> str:
        target = path or os.path.join(self.output_dir, "config.json")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return target

    @classmethod
    def load(cls, path: str) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def validate_checkpoint_compatibility(
    checkpoint_meta: Dict[str, Any],
    expected_config: ExperimentConfig,
) -> None:
    """Ensure a loaded checkpoint matches the target experiment configuration."""
    expected_key = expected_config.checkpoint_compatibility_key()
    ckpt_key = checkpoint_meta.get("checkpoint_compatibility_key")
    if ckpt_key is not None and ckpt_key != expected_key:
        raise ValueError(
            f"Incompatible checkpoint: expected compatibility key '{expected_key}', "
            f"got '{ckpt_key}'."
        )
    for field_name in (
        "pipeline",
        "resolution",
        "model_architecture",
        "model_variant",
        "preprocessing_version",
    ):
        if field_name in checkpoint_meta:
            actual = checkpoint_meta[field_name]
            expected = getattr(expected_config, field_name)
            if actual != expected:
                raise ValueError(
                    f"Incompatible checkpoint field '{field_name}': "
                    f"expected {expected!r}, got {actual!r}."
                )


def validate_feature_cache_compatibility(
    cache_meta: Dict[str, Any],
    expected_config: ExperimentConfig,
) -> None:
    """Ensure a feature cache matches resolution, representation, and preprocessing."""
    expected_key = expected_config.feature_cache_key()
    actual_key = cache_meta.get("feature_cache_key")
    if actual_key is None or actual_key != expected_key:
        raise ValueError(
            f"Incompatible feature cache: expected key '{expected_key}', got '{actual_key}'."
        )
