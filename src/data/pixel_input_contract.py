"""Pixel-only input contract for all three detection pipelines.

The detector must make predictions exclusively from decoded image pixel data
(the canonical Block 1 representation). Non-pixel metadata — original width/
height, aspect ratio, resolution, file size, EXIF/container metadata, camera
info, timestamps, filenames, paths, image IDs, generator names, source rows —
may exist for bookkeeping, grouping, stratification, evaluation and reporting,
but must NEVER enter a model feature matrix or forward pass.

This module defines:
  - the denylist of non-pixel column/feature names,
  - runtime guards for feature matrices and feature-name lists,
  - a feature-schema fingerprint used to detect stale/incompatible caches,
  - a verification of the canonical preprocessing contract shared by all
    pipelines (forensics, RGB, AE).

Note (documented distinction): metadata exclusion does NOT eliminate visual
artifacts caused by original image dimensions or resampling history. The
center-crop + INTER_AREA resize leaves generator-specific resampling
signatures in the pixels themselves. Those are pixel-derived signals; they
are a dataset shortcut risk, not metadata leakage, and are not removed here.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Contract identity
# ---------------------------------------------------------------------------

PIXEL_ONLY_SCHEMA_VERSION = 2
"""Version of the pixel-only feature schema. Bump when feature definitions change."""

CANONICAL_PREPROCESSING_ID = "centered_square_crop+INTER_AREA+256x256+RGB_uint8"
"""Identity of the single canonical preprocessing shared by all three pipelines."""


class PixelOnlyContractError(ValueError):
    """Raised when non-pixel metadata would enter a model input."""


# ---------------------------------------------------------------------------
# Denylist
# ---------------------------------------------------------------------------

NON_PIXEL_COLUMN_NAMES = frozenset({
    # labels may be training targets, never predictive features
    "label_a", "label_b", "label", "target", "y",
    # dataset bookkeeping / identity
    "image_id", "sample_idx", "split", "source_path", "source_file",
    "source_row_group", "source_row", "caption", "generator_name", "dataset",
    "generator", "source", "filename", "file_path", "path", "filepath",
    # encoded-file / capture metadata
    "width", "height", "original_width", "original_height", "aspect_ratio",
    "aspect", "resolution", "original_resolution", "pixels", "pixel_count",
    "file_size", "byte_len", "bytes", "filesize", "n_bytes", "size_bytes",
    "exif", "gps", "timestamp", "camera", "camera_make", "camera_model",
    "make", "model", "color_profile", "icc_profile", "quantization_table",
    "q0_sum", "q0_hash", "n_qtables", "format", "mode", "dhash", "sha256",
    "pixel_sha256", "dhash256",
})
"""Exact column names that must never appear in a model feature matrix."""

NON_PIXEL_NAME_PATTERNS = (
    re.compile(r"(^|_)(width|height|aspect|resolution|size|bytes)(_|$)"),
    re.compile(r"exif|gps|timestamp|camera|icc_|quantization_table|q_table"),
    re.compile(r"filename|file_path|filepath|source_path|source_row|image_id"),
    re.compile(r"generator|label_b|caption|^split$|^model$|^make$"),
)
"""Substrings/patterns that identify non-pixel metadata-derived features."""


def is_non_pixel_name(name: str) -> bool:
    """Return True if *name* identifies non-pixel metadata (forbidden as a feature)."""
    low = str(name).strip().lower()
    if low in NON_PIXEL_COLUMN_NAMES:
        return True
    return any(p.search(low) for p in NON_PIXEL_NAME_PATTERNS)


def assert_pixel_only_feature_names(
    names: Iterable[str], context: str = "feature matrix"
) -> None:
    """Raise PixelOnlyContractError if any non-pixel metadata name is present."""
    forbidden = [str(n) for n in names if is_non_pixel_name(str(n))]
    if forbidden:
        raise PixelOnlyContractError(
            f"Pixel-only input contract violated in {context}: non-pixel metadata "
            f"columns must not enter model inputs: {forbidden}"
        )


def assert_pixel_only_matrix(
    X, feature_names: Sequence[str], context: str = "feature matrix"
) -> None:
    """Validate a feature matrix: 2D, matching names, and pixel-only columns."""
    if len(feature_names) != X.shape[1]:
        raise PixelOnlyContractError(
            f"{context}: feature count mismatch: X has {X.shape[1]} columns, "
            f"{len(feature_names)} names given."
        )
    assert_pixel_only_feature_names(feature_names, context=context)


# ---------------------------------------------------------------------------
# Feature-schema fingerprint (cache staleness / incompatibility detection)
# ---------------------------------------------------------------------------

def feature_schema_fingerprint(feature_names: Sequence[str]) -> str:
    """Return a stable fingerprint of an ordered pixel-only feature schema.

    The fingerprint covers the ordered feature names and the canonical
    preprocessing identity. Caches written under a different fingerprint are
    stale/incompatible and must not be silently reused.
    """
    payload = "|".join(
        [f"v{PIXEL_ONLY_SCHEMA_VERSION}", CANONICAL_PREPROCESSING_ID, *map(str, feature_names)]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def verify_cache_schema(
    cached_fingerprint: str | None,
    feature_names: Sequence[str],
    context: str = "feature cache",
) -> None:
    """Verify a loaded cache against the current feature schema.

    Legacy caches without a fingerprint are accepted only if every stored
    feature name passes the pixel-only contract; a mismatched fingerprint
    raises, forcing regeneration instead of silent reuse.
    """
    assert_pixel_only_feature_names(feature_names, context=context)
    expected = feature_schema_fingerprint(feature_names)
    if cached_fingerprint is not None and cached_fingerprint != expected:
        raise PixelOnlyContractError(
            f"{context}: stale/incompatible feature schema "
            f"(cache={cached_fingerprint}, current={expected}). "
            f"Regenerate the cache; do not silently reuse it."
        )


# ---------------------------------------------------------------------------
# Canonical preprocessing verification
# ---------------------------------------------------------------------------

def verify_canonical_preprocessing() -> None:
    """Verify all pipelines share the canonical preprocessing contract.

    Checks the constants in src.data.preprocessing against the contract
    identity (centered square crop, INTER_AREA, 256x256 RGB).
    """
    from src.data import preprocessing as pp

    if pp.CANONICAL_SIZE != 256:
        raise PixelOnlyContractError(
            f"Canonical preprocessing changed: CANONICAL_SIZE={pp.CANONICAL_SIZE}, expected 256."
        )
    import cv2

    if pp.INTERPOLATION != cv2.INTER_AREA:
        raise PixelOnlyContractError(
            "Canonical preprocessing changed: INTERPOLATION is not cv2.INTER_AREA."
        )
