"""Phase 4 — Split-Aware and Resolution-Aware Forensic Feature Provider.

Loads canonical 256x256 training features from `data/forensic_dataset/features.parquet`
when available, and computes features on-demand for validation/test or non-256
resolutions using `ForensicPipeline` and `SplitImageDataset`, with strict
versioned+resolution-keyed caching.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.split_dataset import SplitImageDataset, build_stratified_subset_indices
from src.experiments.config import (
    ExperimentConfig,
    validate_feature_cache_compatibility,
)
from src.forensics.branch_f.registry import FeatureRegistry
from src.forensics.dataset import ForensicDataset
from src.data.pixel_input_contract import (
    assert_pixel_only_feature_names,
    feature_schema_fingerprint,
    verify_cache_schema,
)
from src.forensics.pipeline import ForensicPipeline

CANONICAL_FORENSIC_BRANCHES: Tuple[str, ...] = ("A", "B", "C_LBP", "D_MFR", "E")


def _shared_all111_paths(
    split: str, cache_dir: str, resolution: int
) -> Tuple[str, str]:
    """Paths of the shared full-111 feature cache for one split/resolution."""
    stem = f"forensic_{split}_r{resolution}_all111"
    return (
        os.path.join(cache_dir, f"{stem}.npz"),
        os.path.join(cache_dir, f"{stem}.json"),
    )


def _try_load_shared_all111(
    split: str,
    cache_dir: str,
    resolution: int,
    feature_names: Sequence[str],
) -> Optional[Tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
    """Load X for `feature_names` by column-slicing the shared full-111 cache.

    Column-order contract: the JSON's "column_features" lists the true column
    order. Legacy caches (written before that key existed) store columns in
    `resolve_forensic_feature_names({"budget": 111})` order even though their
    JSON mislabels them as registry order — the fallback below is the legacy
    writer's actual order.
    """
    full_npz, full_json = _shared_all111_paths(split, cache_dir, resolution)
    if not (os.path.isfile(full_npz) and os.path.isfile(full_json)):
        return None
    with open(full_json, "r", encoding="utf-8") as f:
        c_meta = json.load(f)
    if c_meta.get("split") != split:
        return None
    order = list(
        c_meta.get("column_features")
        or resolve_forensic_feature_names({"budget": 111}, dataset_dir=ForensicDataset.DEFAULT_DATASET_DIR)
    )
    # Pixel-only contract: reject stale/incompatible cached schemas outright.
    verify_cache_schema(c_meta.get("schema_fingerprint"), order, context=f"shared all111 cache ({split})")
    name_to_idx = {n: i for i, n in enumerate(order)}
    if not all(n in name_to_idx for n in feature_names):
        return None
    loaded = np.load(full_npz, allow_pickle=False)
    if loaded["X"].shape[1] != len(order):
        return None
    col_idxs = [name_to_idx[n] for n in feature_names]
    meta_df = pd.DataFrame(
        {
            "sample_idx": loaded["sample_idx"],
            "image_id": loaded["image_id"],
            "label_a": loaded["label_a"],
            "label_b": loaded["label_b"],
            "generator_name": loaded["generator_name"],
            "split": split,
        }
    )
    return (
        loaded["X"][:, col_idxs].astype(np.float32),
        loaded["y"].astype(np.int64),
        meta_df,
    )


def _write_shared_all111(
    split: str,
    cache_dir: str,
    resolution: int,
    column_features: Sequence[str],
    X_all: np.ndarray,
    y: np.ndarray,
    meta_df: pd.DataFrame,
) -> None:
    """Atomically write the shared full-111 cache with a truthful column-order key."""
    full_npz, full_json = _shared_all111_paths(split, cache_dir, resolution)
    tmp_npz = f"{full_npz}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        X=X_all,
        y=y,
        sample_idx=meta_df["sample_idx"].to_numpy(dtype=np.int64),
        image_id=meta_df["image_id"].to_numpy(dtype=str),
        label_a=meta_df["label_a"].to_numpy(dtype=np.int64),
        label_b=meta_df["label_b"].to_numpy(dtype=np.int64),
        generator_name=meta_df["generator_name"].to_numpy(dtype=str),
    )
    os.replace(tmp_npz, full_npz)
    tmp_json = f"{full_json}.tmp.json"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split": split,
                "resolution": resolution,
                "column_features": list(column_features),
                "schema_fingerprint": feature_schema_fingerprint(column_features),
                "num_samples": int(len(y)),
            },
            f,
            indent=2,
        )
    os.replace(tmp_json, full_json)


def resolve_forensic_feature_names(
    feature_representation: Dict[str, Any],
    dataset_dir: str = ForensicDataset.DEFAULT_DATASET_DIR,
) -> List[str]:
    """Resolve ordered list of forensic feature names from config specification."""
    registry = FeatureRegistry()
    all_names = registry.feature_names
    by_name = {e.name: e for e in registry.entries}

    if "feature_names" in feature_representation and feature_representation["feature_names"] is not None:
        names = list(feature_representation["feature_names"])
        for n in names:
            if n not in by_name:
                raise KeyError(f"Unknown forensic feature '{n}'.")
        return names

    if "budget" in feature_representation and feature_representation["budget"] is not None:
        budget = int(feature_representation["budget"])
        manifest_path = os.path.join(
            dataset_dir, "selected", f"selected_features_{budget}.json"
        )
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                return list(json.load(f)["features"])
        return all_names[:budget]

    if "branches" in feature_representation and feature_representation["branches"] is not None:
        branches = set(feature_representation["branches"])
        selected = [e.name for e in registry.entries if e.branch in branches]
        if not selected:
            raise ValueError(f"No features found for branches={branches}")
        return selected

    return all_names


def load_or_extract_forensic_split(
    split: str,
    config: ExperimentConfig,
    cache_dir: Optional[str] = "outputs/feature_cache",
    dataset_dir: str = ForensicDataset.DEFAULT_DATASET_DIR,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str]]:
    """Return (X, y, metadata_df, feature_names) for the requested split & config.

    - Uses `data/forensic_dataset/features.parquet` directly for train @ 256x256.
    - Extracts via `ForensicPipeline` on `SplitImageDataset` for val/test or non-256
      resolutions, with compatibility-checked `.npz` caching when `cache_dir` is set.
    """
    feature_names = resolve_forensic_feature_names(
        config.feature_representation, dataset_dir=dataset_dir
    )

    # Fast path: materialized train @ 256x256
    if split == "train" and config.resolution == 256 and os.path.isdir(dataset_dir):
        ds = ForensicDataset(
            dataset_dir=dataset_dir,
            feature_names=feature_names,
            split="train",
        )
        X = ds.get_features()
        y = ds.get_labels()
        meta_df = ds.get_metadata()

        if config.train_fraction < 1.0:
            chosen = build_stratified_subset_indices(
                labels=y.tolist(),
                fraction=config.train_fraction,
                seed=config.seed,
                split="train",
            )
            X = X[chosen]
            y = y[chosen]
            meta_df = meta_df.iloc[chosen].reset_index(drop=True)

        if max_samples is not None and len(y) > max_samples:
            X = X[:max_samples]
            y = y[:max_samples]
            meta_df = meta_df.iloc[:max_samples].reset_index(drop=True)

        return X, y, meta_df, feature_names

    # Shared full-111 cache (P2/P3): slice columns instead of re-extracting images.
    if cache_dir is not None and max_samples is None and config.resolution == 256:
        os.makedirs(cache_dir, exist_ok=True)
        shared = _try_load_shared_all111(split, cache_dir, config.resolution, feature_names)
        if shared is not None:
            X_s, y_s, meta_s = shared
            return X_s, y_s, meta_s, feature_names

    # Cache check (only when max_samples is None so partial smoke runs don't pollute full cache)
    cache_npz = None
    cache_json = None
    if cache_dir is not None and max_samples is None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = config.feature_cache_key()
        frac_tag = f"_f{int(round(config.train_fraction * 100))}" if split == "train" else ""
        stem = f"forensic_{split}_r{config.resolution}{frac_tag}_{cache_key}"
        cache_npz = os.path.join(cache_dir, f"{stem}.npz")
        cache_json = os.path.join(cache_dir, f"{stem}.json")

        if os.path.isfile(cache_npz) and os.path.isfile(cache_json):
            with open(cache_json, "r", encoding="utf-8") as f:
                c_meta = json.load(f)
            validate_feature_cache_compatibility(c_meta, config)
            if c_meta.get("split") == split and c_meta.get("feature_names") == feature_names:
                loaded = np.load(cache_npz, allow_pickle=False)
                meta_df = pd.DataFrame({
                    "sample_idx": loaded["sample_idx"],
                    "image_id": loaded["image_id"],
                    "label_a": loaded["label_a"],
                    "label_b": loaded["label_b"],
                    "generator_name": loaded["generator_name"],
                    "split": split,
                })
                return (
                    loaded["X"].astype(np.float32),
                    loaded["y"].astype(np.int64),
                    meta_df,
                    feature_names,
                )

    # On-demand extraction from SplitImageDataset
    img_ds = SplitImageDataset(
        split=split,
        resolution=config.resolution,
        train_fraction=config.train_fraction if split == "train" else 1.0,
        subset_seed=config.seed,
        return_metadata=True,
    )
    n_target = len(img_ds) if max_samples is None else min(len(img_ds), int(max_samples))
    pipeline = ForensicPipeline(branches=CANONICAL_FORENSIC_BRANCHES)

    X_rows: List[List[float]] = []
    full_rows: List[List[float]] = []
    y_rows: List[int] = []
    meta_rows: List[Dict[str, Any]] = []

    want_shared = (
        cache_dir is not None
        and max_samples is None
        and config.resolution == 256
        and split in ("validation", "test")
    )
    shared_cols: Optional[List[str]] = None
    if want_shared:
        all_111 = FeatureRegistry().feature_names
        if set(feature_names).issubset(set(all_111)):
            shared_cols = list(all_111)

    for idx in range(n_target):
        img_tensor, label_a, meta = img_ds[idx]
        feat_dict = pipeline.extract(img_tensor)
        X_rows.append([float(feat_dict[name]) for name in feature_names])
        if shared_cols is not None:
            full_rows.append([float(feat_dict[name]) for name in shared_cols])
        y_rows.append(int(label_a))
        meta_rows.append(meta)

    X_arr = np.asarray(X_rows, dtype=np.float32)
    y_arr = np.asarray(y_rows, dtype=np.int64)
    meta_df = pd.DataFrame(meta_rows)

    if cache_npz is not None and cache_json is not None:
        np.savez_compressed(
            cache_npz,
            X=X_arr,
            y=y_arr,
            sample_idx=meta_df["sample_idx"].to_numpy(dtype=np.int64),
            image_id=meta_df["image_id"].to_numpy(dtype=str),
            label_a=meta_df["label_a"].to_numpy(dtype=np.int64),
            label_b=meta_df["label_b"].to_numpy(dtype=np.int64),
            generator_name=meta_df["generator_name"].to_numpy(dtype=str),
        )
        with open(cache_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "feature_cache_key": config.feature_cache_key(),
                    "split": split,
                    "resolution": config.resolution,
                    "preprocessing_version": config.preprocessing_version,
                    "feature_names": feature_names,
                    "num_samples": int(len(y_arr)),
                },
                f,
                indent=2,
            )

    if shared_cols is not None and full_rows:
        full_npz, _full_json = _shared_all111_paths(split, cache_dir, config.resolution)
        if not os.path.isfile(full_npz):  # never overwrite an existing shared cache
            _write_shared_all111(
            split,
            cache_dir,
            config.resolution,
            shared_cols,
            np.asarray(full_rows, dtype=np.float32),
            np.asarray(y_rows, dtype=np.int64),
            meta_df,
        )

    return X_arr, y_arr, meta_df, feature_names
