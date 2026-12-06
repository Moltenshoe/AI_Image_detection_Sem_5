"""Unified Three-Pipeline Prediction Score Interface (Forensics, RGB, AE).

Provides a common prediction contract across all three independent pipelines:
    Columns: sample_idx, image_id, split, label_a, label_b, generator_name, raw_score
where AI-generated is consistently the positive class (label_a == 1, higher score -> AI).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.ae.dataset import AEDictAdapter
from src.ae.inference import HybridDetectorBundle
from src.data.split_dataset import GENERATOR_NAMES, SplitImageDataset, create_dataloader
from src.evaluation.evaluator import ModelEvaluator
from src.rgb.split_dataset import RGBSplitDataset
from src.training.forensic_features import load_or_extract_forensic_split
from src.training.models import LightGBMClassifierWrapper

PREDICTION_COLUMNS = (
    "sample_idx",
    "image_id",
    "split",
    "label_a",
    "label_b",
    "generator_name",
    "raw_score",
)


def _standardize_df(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Prediction DataFrame missing required columns: {missing}")
    out = df[list(PREDICTION_COLUMNS)].copy()
    out["sample_idx"] = out["sample_idx"].astype(int)
    out["image_id"] = out["image_id"].astype(str)
    out["split"] = out["split"].astype(str)
    out["label_a"] = out["label_a"].astype(int)
    out["label_b"] = out["label_b"].astype(int)
    out["generator_name"] = out["generator_name"].astype(str)
    out["raw_score"] = out["raw_score"].astype(np.float64)
    return out.sort_values("sample_idx").reset_index(drop=True)


def predict_forensic_or_rgb(
    experiment_dir: str,
    split: str,
    allowed_sample_idxs: Optional[Sequence[int]] = None,
    max_samples: Optional[int] = None,
    num_workers: int = 0,
    device: str = "auto",
    feature_cache_dir: Optional[str] = "outputs/feature_cache",
) -> pd.DataFrame:
    """Run a trained Forensics or RGB experiment and return standardized predictions."""
    ev = ModelEvaluator(experiment_dir=experiment_dir, device=device)
    df, _ = ev._predict_split(
        split=split,
        max_samples=max_samples,
        num_workers=num_workers,
        feature_cache_dir=feature_cache_dir,
    )
    df = df.rename(columns={"score": "raw_score"})
    if allowed_sample_idxs is not None:
        allowed = {int(i) for i in allowed_sample_idxs}
        df = df[df["sample_idx"].isin(allowed)]
    return _standardize_df(df)


def predict_ae_bundle(
    bundle_path: str,
    split: str,
    allowed_sample_idxs: Optional[Sequence[int]] = None,
    batch_size: int = 16,
    num_workers: int = 0,
    device: str = "auto",
    use_amp: bool = True,
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    """Run a saved HybridDetectorBundle on `split` and return standardized predictions.

    HybridDetectorBundle outputs P(AI | features) in [0, 1] where higher -> AI (label 1).
    """
    bundle = HybridDetectorBundle.load(bundle_path, device=device)
    ds = AEDictAdapter(
        split=split,
        class_filter=None,
        allowed_sample_idxs=allowed_sample_idxs,
    )
    if max_samples is not None and len(ds) > max_samples:
        ds_eval: Any = torch.utils.data.Subset(ds, list(range(int(max_samples))))
    else:
        ds_eval = ds

    loader = create_dataloader(
        ds_eval, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    df_scores, _ = bundle.score_loader(loader, default_split=split, use_amp=use_amp)

    # Attach label_b / generator_name via SplitImageDataset metadata (no image decoding)
    meta_ds = SplitImageDataset(split=split, resolution=256, allowed_sample_idxs=allowed_sample_idxs)
    meta_map = {
        m["sample_idx"]: (m["label_b"], m["generator_name"])
        for m in meta_ds.get_metadata_records()
    }
    df_scores["label_b"] = [meta_map.get(int(s), (-1, "Unknown"))[0] for s in df_scores["sample_idx"]]
    df_scores["generator_name"] = [meta_map.get(int(s), (-1, "Unknown"))[1] for s in df_scores["sample_idx"]]
    df_scores["raw_score"] = df_scores["score_hybrid"].astype(np.float64)
    return _standardize_df(df_scores)


def standardize_ae_scores_dataframe(
    df: pd.DataFrame,
    score_col: str = "score_hybrid",
    invert_score: bool = False,
    split_meta_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Standardize an existing AE score DataFrame (e.g. from DualAEInference or HybridAEInference).

    Args:
        df: DataFrame with sample_idx, image_id, split, label_a, and `score_col`.
        score_col: Column containing continuous AE score.
        invert_score: Set True only if lower raw score indicates AI; by default AE
            log-ratio `log(e_real) - log(e_ai)` and hybrid `P(AI)` already have
            higher = AI (label_a == 1).
        split_meta_df: Optional DataFrame with sample_idx, label_b, generator_name.
    """
    out = df.copy()
    if "label_b" not in out.columns or "generator_name" not in out.columns:
        if split_meta_df is not None:
            meta_cols = split_meta_df[["sample_idx", "label_b", "generator_name"]].drop_duplicates("sample_idx")
            out = out.merge(meta_cols, on="sample_idx", how="left")
        else:
            out["label_b"] = out.get("label_b", -1)
            out["generator_name"] = out["label_a"].map(lambda la: "Real" if int(la) == 0 else "AI")

    scores = out[score_col].to_numpy(dtype=np.float64)
    out["raw_score"] = -scores if invert_score else scores
    return _standardize_df(out)


def align_pipeline_predictions(
    forensic_df: pd.DataFrame,
    rgb_df: pd.DataFrame,
    ae_df: pd.DataFrame,
) -> pd.DataFrame:
    """Explicitly join Forensics, RGB, and AE predictions by stable sample identity."""
    f = _standardize_df(forensic_df).rename(columns={"raw_score": "score_forensic"})
    r = _standardize_df(rgb_df).rename(columns={"raw_score": "score_rgb"})
    a = _standardize_df(ae_df).rename(columns={"raw_score": "score_ae"})

    merged = f.merge(
        r[["sample_idx", "image_id", "split", "label_a", "score_rgb"]],
        on="sample_idx",
        suffixes=("", "_rgb"),
        how="inner",
    )
    if not (merged["image_id"] == merged["image_id_rgb"]).all():
        raise ValueError("image_id mismatch between Forensics and RGB predictions.")
    if not (merged["split"] == merged["split_rgb"]).all():
        raise ValueError("split mismatch between Forensics and RGB predictions.")
    if not (merged["label_a"] == merged["label_a_rgb"]).all():
        raise ValueError("label_a mismatch between Forensics and RGB predictions.")

    merged = merged.merge(
        a[["sample_idx", "image_id", "split", "label_a", "score_ae"]],
        on="sample_idx",
        suffixes=("", "_ae"),
        how="inner",
    )
    if not (merged["image_id"] == merged["image_id_ae"]).all():
        raise ValueError("image_id mismatch between Forensics and AE predictions.")
    if not (merged["split"] == merged["split_ae"]).all():
        raise ValueError("split mismatch between Forensics and AE predictions.")
    if not (merged["label_a"] == merged["label_a_ae"]).all():
        raise ValueError("label_a mismatch between Forensics and AE predictions.")

    keep_cols = [
        "sample_idx",
        "image_id",
        "split",
        "label_a",
        "label_b",
        "generator_name",
        "score_forensic",
        "score_rgb",
        "score_ae",
    ]
    return merged[keep_cols].sort_values("sample_idx").reset_index(drop=True)
