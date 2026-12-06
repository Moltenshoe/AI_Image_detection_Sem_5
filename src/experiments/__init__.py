"""Experiment configuration and registry package."""

from .config import (
    SUPPORTED_PIPELINES,
    SUPPORTED_VALIDATION_PROTOCOLS,
    SUPPORTED_VARIANTS,
    ExperimentConfig,
    validate_checkpoint_compatibility,
    validate_feature_cache_compatibility,
)
from .registry import ExperimentRegistry, build_default_registry

__all__ = [
    "ExperimentConfig",
    "ExperimentRegistry",
    "SUPPORTED_PIPELINES",
    "SUPPORTED_VALIDATION_PROTOCOLS",
    "SUPPORTED_VARIANTS",
    "build_default_registry",
    "validate_checkpoint_compatibility",
    "validate_feature_cache_compatibility",
]
