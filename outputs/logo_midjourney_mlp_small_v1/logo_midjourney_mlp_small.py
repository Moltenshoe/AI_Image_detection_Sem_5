"""Leave-One-Generator-Out (LOGO) experiment: TinyMLP-Small, held-out generator = Midjourney.

Isolated, additive runner. It reuses the project's existing building blocks without
modifying them:

- `src.training.models.build_model` / `TinyMLP` (identical architecture + forward
  pass, including the in-model feature standardization buffers)
- `src.training.trainer.PyTorchTrainer` (identical optimizer/scheduler/early
  stopping/checkpointing)
- feature provider: train features from the materialized
  `data/forensic_dataset/features.parquet` (same 111 canonical columns);
  validation and test features are column-sliced from EXISTING shared all-111
  caches (`outputs/feature_cache/`, `outputs/phase7_test_evaluation_v1/feature_cache/`),
  verified against their schema fingerprint and read strictly read-only
- `src.evaluation.metrics` / `src.evaluation.analysis` / `src.evaluation.visualizations`
- `src.fusion.late_fusion.get_fusion_validation_partitions` (canonical
  ae_val / fusion_cal / threshold_sel partition)

Protocol (see README.md in this folder):
  train      : all Real + all AI from SD2.1, SDXL, SD3, DALL-E3 (Midjourney removed)
  validation : all Midjourney rows removed; early stopping / best checkpoint on the
               full filtered validation split (same protocol as the baseline);
               threshold frozen on the filtered `threshold_sel` partition only
               (balanced-accuracy criterion)
  test       : full official test split (45,000), frozen threshold, no fitting

Nothing outside `outputs/logo_midjourney_mlp_small_v1/` is written. The feature
cache is read-only here (no new cache files are produced).

Usage:
    .venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_midjourney_mlp_small.py
    .venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_midjourney_mlp_small.py --compare-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, "4")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import TensorDataset

from src.data.pixel_input_contract import assert_pixel_only_feature_names, verify_cache_schema
from src.data.split_dataset import create_dataloader
from src.evaluation.analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from src.evaluation.metrics import compute_binary_metrics, compute_tpr_at_fpr, select_threshold_on_validation
from src.evaluation.test_artifacts import get_software_versions
from src.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_pr_curve,
    plot_roc_curve,
    plot_score_distribution,
    plot_training_curves,
)
from src.experiments.config import ExperimentConfig
from src.forensics.dataset import ForensicDataset
from src.fusion.late_fusion import get_fusion_validation_partitions
from src.training.forensic_features import resolve_forensic_feature_names
from src.training.models import TinyMLP, build_model
from src.training.resource_safety import atomic_write_json, atomic_write_parquet, configure_cpu_threads
from src.training.trainer import PyTorchTrainer

# ==============================================================================
# CONFIGURATION
# ==============================================================================
OUT_DIR = Path(__file__).resolve().parent
BASELINE_EXPERIMENT_ID = "forensic_mlp_small_b111_r256_f100"
# Source of the baseline. Phase 6 is the run whose checkpoint Phase 7 evaluated on test
# (its threshold_sel frozen threshold is 0.7944972417902025). The older copy under
# outputs/experiments/ used the full validation split for threshold selection and has a
# degenerate full-population ROC-AUC (0.4803 vs threshold_sel 0.9910); it is NOT a
# valid comparison point and is not used here.
BASELINE_EXPERIMENT_DIR = PROJECT_ROOT / "outputs" / "forensic_matrix_phase6_v1" / BASELINE_EXPERIMENT_ID
BASELINE_PHASE7_DIR = PROJECT_ROOT / "outputs" / "phase7_test_evaluation_v1" / "per_experiment" / BASELINE_EXPERIMENT_ID
BASELINE_TEST_PREDICTIONS = (
    PROJECT_ROOT / "outputs" / "phase7_test_evaluation_v1" / "test_predictions" / f"{BASELINE_EXPERIMENT_ID}.parquet"
)

LOGO_EXPERIMENT_ID = "logo_midjourney_mlp_small_b111_r256_f100"
HELD_OUT_GENERATOR = "Midjourney"
SEEN_GENERATORS = ("SD2.1", "SDXL", "SD3", "DALL-E3")
REAL_GENERATOR = "Real"

DATASET_DIR = "data/forensic_dataset"
FEATURE_CACHE_DIR = "outputs/feature_cache"  # read-only: existing shared all-111 caches
# Existing test all-111 cache written by the Phase 7 evaluation (2026-12-06). Read-only.
PHASE7_TEST_FEATURE_CACHE = "outputs/phase7_test_evaluation_v1/feature_cache"
THREADS = 4
DEVICE = "cpu"

# Baseline hyperparameters (copied verbatim from the baseline config.json)
BASELINE_CONFIG = {
    "resolution": 256,
    "train_fraction": 1.0,
    "feature_representation": {"budget": 111},
    "model_architecture": "tiny_mlp",
    "model_variant": "small",
    "model_params": {"hidden_dims": [64, 32], "dropout": 0.2},
    "optimizer": {"name": "adamw", "lr": 0.001, "weight_decay": 0.0001},
    "scheduler": {"name": "reduce_on_plateau", "factor": 0.5, "patience": 4, "min_lr": 1e-06},
    "batch_size": 128,
    "max_epochs": 40,
    "early_stopping": {"patience": 8, "min_delta": 1e-05, "monitor": "val_loss"},
    "seed": 42,
    "dataset_version": "defactify_v1",
    "preprocessing_version": "v2",
    "validation_protocol": "standard_val",
    "use_amp": True,
}


# ==============================================================================
# Helpers
# ==============================================================================
def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity_hash(sample_idx: np.ndarray, image_ids: np.ndarray) -> str:
    h = hashlib.sha256()
    for s, i in zip(sample_idx.tolist(), image_ids.tolist()):
        h.update(f"{int(s)}:{i}\n".encode("utf-8"))
    return h.hexdigest()


def _generator_counts(gen: np.ndarray, label: np.ndarray) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for g in sorted(set(gen.tolist())):
        m = gen == g
        out[g] = {"total": int(m.sum()), "real": int((label[m] == 0).sum()), "ai": int((label[m] == 1).sum())}
    return out


def _predict(model: torch.nn.Module, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    scores: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[start : start + batch_size], dtype=np.float32))
            scores.append(torch.sigmoid(model(xb)).squeeze(-1).cpu().numpy())
    return np.concatenate(scores).astype(np.float64)


def _population_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, Any]:
    m = compute_binary_metrics(y, s, threshold=thr)
    m["tpr_at_10pct_fpr"] = compute_tpr_at_fpr(y, s, 0.10)
    return m


def _per_generator_vs_real(df: pd.DataFrame, thr: float, generators: Tuple[str, ...]) -> List[Dict[str, Any]]:
    """Generator vs Real pooled metrics (identical definition to Phase 7 per_generator)."""
    real = df[df["label_a"] == 0]
    recs = []
    for g in generators:
        sub = df[df["generator_name"] == g]
        y = np.concatenate([np.zeros(len(real), dtype=np.int64), np.ones(len(sub), dtype=np.int64)])
        s = np.concatenate([real["score"].to_numpy(), sub["score"].to_numpy()])
        m = _population_metrics(y, s, thr)
        recs.append(
            {
                "generator": g,
                "n": int(len(sub)),
                "n_real": int(len(real)),
                "n_ai": int(len(sub)),
                "recall": float((sub["score"].to_numpy() >= thr).mean()),
                "specificity": float((real["score"].to_numpy() < thr).mean()),
                "roc_auc_vs_real": m["roc_auc"],
                "pr_auc_vs_real": m["pr_auc"],
                "tpr_at_1pct_fpr": m["tpr_at_1pct_fpr"],
                "tpr_at_5pct_fpr": m["tpr_at_5pct_fpr"],
                "tn": m["confusion_matrix"]["tn"],
                "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"],
                "tp": m["confusion_matrix"]["tp"],
                "mean_score": float(sub["score"].mean()),
                "median_score": float(np.median(sub["score"])),
            }
        )
    return recs


def _load_baseline() -> Dict[str, Any]:
    """Load the baseline (all-5-generator) MLP-small artifacts, read-only."""
    with open(BASELINE_EXPERIMENT_DIR / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(BASELINE_EXPERIMENT_DIR / "experiment_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(BASELINE_PHASE7_DIR / "metrics.json", "r", encoding="utf-8") as f:
        phase7 = json.load(f)
    with open(BASELINE_EXPERIMENT_DIR / "validation_results.json", "r", encoding="utf-8") as f:
        val_res = json.load(f)
    preds = pd.read_parquet(BASELINE_TEST_PREDICTIONS)
    return {"config": cfg, "metadata": meta, "phase7": phase7, "validation_results": val_res, "predictions": preds}


def _assert_baseline_consistent(b: Dict[str, Any]) -> None:
    """Verify the baseline artifacts agree with each other and with the config we copy."""
    for k, v in BASELINE_CONFIG.items():
        if b["config"][k] != v:
            raise RuntimeError(f"Baseline config mismatch for '{k}': {b['config'][k]!r} != {v!r}")
    thr = float(b["phase7"]["threshold"])
    if abs(thr - float(b["metadata"]["frozen_threshold"])) > 1e-12:
        raise RuntimeError("Baseline Phase 7 threshold disagrees with baseline experiment_metadata.")
    p = b["predictions"]
    if len(p) != 45000 or set(p["split"].unique()) != {"test"}:
        raise RuntimeError("Baseline test predictions are not the full 45,000-row test split.")
    recomputed = roc_auc_score(p["label_a"], p["raw_score"])
    if abs(recomputed - float(b["phase7"]["test"]["roc_auc"])) > 1e-9:
        raise RuntimeError("Baseline Phase 7 ROC-AUC does not reproduce from its prediction table.")
    # Phase 9 reports the baseline full-validation ROC-AUC (0.9909) for this run; it must
    # reproduce from the stored validation prediction table (no dependence on a re-run).
    vp = pd.read_parquet(BASELINE_EXPERIMENT_DIR / "validation_predictions.parquet")
    recomputed_val = roc_auc_score(vp["label_a"], vp["raw_score"])
    groups = b["validation_results"]["metric_groups"]
    b["full_val_auc"] = float(groups["full_validation"]["metrics"]["roc_auc"])
    if abs(recomputed_val - b["full_val_auc"]) > 1e-9:
        raise RuntimeError("Baseline stored validation ROC-AUC disagrees with its full-population validation results.")
    if abs(b["full_val_auc"] - 0.9909274666666666) > 1e-9:
        raise RuntimeError("Baseline full-validation ROC-AUC differs from the Phase 9 reported 0.9909.")
    if not (vp["sample_idx"].is_unique and len(vp) == 9000):
        raise RuntimeError("Baseline validation predictions are not the full 9,000-row validation split.")


# ==============================================================================
# 1. Data: strict generator hold-out
# ==============================================================================
def build_splits(seed: int) -> Dict[str, Any]:
    cfg = ExperimentConfig(
        experiment_id=LOGO_EXPERIMENT_ID,
        pipeline="forensic",
        output_dir=str(OUT_DIR / "run"),
        checkpoint_dir=str(OUT_DIR / "run" / "checkpoints"),
        **BASELINE_CONFIG,
    )
    feature_names = resolve_forensic_feature_names({"budget": 111}, dataset_dir=DATASET_DIR)
    assert_pixel_only_feature_names(feature_names, context="LOGO feature list")

    # ---- Train (materialized features.parquet) ----
    ds = ForensicDataset(dataset_dir=DATASET_DIR, feature_names=feature_names, split="train")
    X_tr_all, y_tr_all, meta_tr_all = ds.get_features(), ds.get_labels().astype(np.int64), ds.get_metadata()
    gen_tr = meta_tr_all["generator_name"].astype(str).to_numpy()
    keep_tr = gen_tr != HELD_OUT_GENERATOR
    gen_tr_kept = gen_tr[keep_tr]
    X_tr, y_tr, meta_tr = X_tr_all[keep_tr], y_tr_all[keep_tr], meta_tr_all[keep_tr].reset_index(drop=True)

    # ---- Validation (existing shared all-111 cache, read-only) ----
    X_va_all, y_va_all, meta_va_all, _ = load_shared_all111("validation", feature_names, FEATURE_CACHE_DIR)
    y_va_all = y_va_all.astype(np.int64)
    gen_va = meta_va_all["generator_name"].astype(str).to_numpy()
    keep_va = gen_va != HELD_OUT_GENERATOR
    gen_va_kept = gen_va[keep_va]
    X_va, y_va, meta_va = X_va_all[keep_va], y_va_all[keep_va], meta_va_all[keep_va].reset_index(drop=True)

    # ---- Canonical 3-way validation partition (unchanged), then filter ----
    parts = get_fusion_validation_partitions(seed=seed)
    va_sidx = meta_va_all["sample_idx"].to_numpy(dtype=np.int64)
    part_of: Dict[int, str] = {}
    for name in ("ae_val", "fusion_cal", "threshold_sel"):
        for s in parts[name]:
            part_of[int(s)] = name
    if len(part_of) != len(va_sidx):
        raise RuntimeError("Canonical validation partition does not cover every validation sample exactly once.")
    part_arr = np.array([part_of[int(s)] for s in va_sidx])

    # Baseline protocol (Phase 6): train with early stopping / best-checkpoint selection
    # on the FULL validation split, and report validation metrics over its full
    # population. The only change is that the full validation split here excludes all
    # Midjourney rows. The frozen threshold is still taken exclusively from the
    # `threshold_sel` partition (filtered).
    # `*_mask` index the FILTERED validation arrays (X_va/y_va/meta_va).
    es_mask = np.ones(int(keep_va.sum()), dtype=bool)
    thr_mask = ((part_arr == "threshold_sel") & keep_va)[keep_va]
    if thr_mask.sum() == 0 or es_mask.sum() == 0:
        raise RuntimeError("Empty filtered threshold_sel partition.")

    # ---- Integrity / leakage checks ----
    if HELD_OUT_GENERATOR in set(gen_tr_kept) or HELD_OUT_GENERATOR in set(gen_va_kept):
        raise RuntimeError("Held-out generator still present in train/validation.")
    if set(meta_tr["split"].unique()) != {"train"} or set(meta_va["split"].unique()) != {"validation"}:
        raise RuntimeError("Unexpected split labels in train/validation metadata.")
    if set(meta_tr["image_id"]).intersection(set(meta_va["image_id"])):
        raise RuntimeError("Train/validation image_id overlap.")
    if not (set(gen_tr_kept) | set(gen_va_kept)) <= {REAL_GENERATOR, *SEEN_GENERATORS}:
        raise RuntimeError("Unexpected generator label in train/validation.")
    if not thr_mask.any():
        raise RuntimeError("Empty filtered threshold_sel partition.")
    if set(np.unique(y_tr)) != {0, 1} or set(np.unique(y_va[thr_mask])) != {0, 1}:
        raise RuntimeError("Train or threshold_sel partition lacks one class.")
    for name, X, y, meta in (("train", X_tr, y_tr, meta_tr), ("validation", X_va, y_va, meta_va)):
        if not np.all(np.isfinite(X)):
            raise RuntimeError(f"Non-finite features in {name}.")
        if len(X) != len(y) or len(X) != len(meta):
            raise RuntimeError(f"Shape mismatch in {name}.")

    split_definition = {
        "held_out_generator": HELD_OUT_GENERATOR,
        "seen_generators": list(SEEN_GENERATORS),
        "real_generator": REAL_GENERATOR,
        "seed": seed,
        "train": {
            "source": "data/forensic_dataset/features.parquet (split=='train')",
            "rule": "keep all Real + all AI rows of SD2.1/SDXL/SD3/DALL-E3; drop all Midjourney rows",
            "rows_before": int(len(y_tr_all)),
            "rows_after": int(len(y_tr)),
            "rows_removed_midjourney": int((~keep_tr).sum()),
            "generator_counts_before": _generator_counts(gen_tr, y_tr_all),
            "generator_counts_after": _generator_counts(gen_tr_kept, y_tr),
            "real": int((y_tr == 0).sum()),
            "ai": int((y_tr == 1).sum()),
            "identity_hash_sha256": _identity_hash(meta_tr["sample_idx"].to_numpy(), meta_tr["image_id"].to_numpy()),
            "sample_idx": sorted(int(s) for s in meta_tr["sample_idx"]),
        },
        "validation": {
            "source": "outputs/feature_cache/forensic_validation_r256_all111.npz (read-only)",
            "rule": "drop all Midjourney rows; keep the canonical 3-way partition membership",
            "rows_before": int(len(y_va_all)),
            "rows_after": int(len(y_va)),
            "rows_removed_midjourney": int((~keep_va).sum()),
            "generator_counts_before": _generator_counts(gen_va, y_va_all),
            "generator_counts_after": _generator_counts(gen_va_kept, y_va),
            "identity_hash_sha256": _identity_hash(meta_va["sample_idx"].to_numpy(), meta_va["image_id"].to_numpy()),
            "partitions_before": {n: int((part_arr == n).sum()) for n in ("ae_val", "fusion_cal", "threshold_sel")},
            "partitions_after": {
                "ae_val": int(((part_arr == "ae_val") & keep_va).sum()),
                "fusion_cal": int(((part_arr == "fusion_cal") & keep_va).sum()),
                "threshold_sel": int(thr_mask.sum()),
            },
            "early_stopping_partition": "full filtered validation split (baseline protocol)",
            "threshold_partition": "threshold_sel (filtered, Midjourney removed)",
            "threshold_sel_midjourney_rows_removed": int(((part_arr == "threshold_sel") & ~keep_va).sum()),
            "threshold_sel_sample_ids": sorted(int(s) for s in meta_va["sample_idx"].to_numpy()[thr_mask]),
        },
    }
    return {
        "config": cfg,
        "feature_names": feature_names,
        "X_tr": X_tr, "y_tr": y_tr, "meta_tr": meta_tr,
        "X_va": X_va, "y_va": y_va, "meta_va": meta_va,
        "es_mask": es_mask, "thr_mask": thr_mask,
        "split_definition": split_definition,
    }


# ==============================================================================
# 2. Train
# ==============================================================================
def train(splits: Dict[str, Any]) -> Dict[str, Any]:
    cfg: ExperimentConfig = splits["config"]
    X_tr, y_tr = splits["X_tr"], splits["y_tr"]
    X_va, y_va = splits["X_va"], splits["y_va"]
    es_mask, thr_mask = splits["es_mask"], splits["thr_mask"]
    feature_names = splits["feature_names"]

    model = build_model(cfg, input_dim=len(feature_names))
    if not isinstance(model, TinyMLP):
        raise RuntimeError("Expected TinyMLP from build_model.")
    # Same standardization as the baseline runner: train-split mean/std stored in the
    # model's feature_mean/feature_std buffers (equivalent to StandardScaler, fit on
    # the filtered training split only).
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    model.set_normalization(mean, std)

    tr_ds = TensorDataset(torch.from_numpy(np.array(X_tr, dtype=np.float32, copy=True)),
                          torch.from_numpy(np.array(y_tr, dtype=np.int64, copy=True)))
    va_ds = TensorDataset(torch.from_numpy(np.array(X_va[es_mask], dtype=np.float32, copy=True)),
                          torch.from_numpy(np.array(y_va[es_mask], dtype=np.int64, copy=True)))
    tr_loader = create_dataloader(tr_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, seed=cfg.seed)
    va_loader = create_dataloader(va_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, seed=cfg.seed)

    extra_meta = {
        "feature_names": feature_names,
        "representation": "Full_111",
        "train_sample_count": int(len(y_tr)),
        "train_identity_hash": splits["split_definition"]["train"]["identity_hash_sha256"][:16],
        "validation_partition_mode": "full_filtered_validation_midjourney_removed",
        "held_out_generator": HELD_OUT_GENERATOR,
        "logo_protocol": "outputs/logo_midjourney_mlp_small_v1/README.md",
    }
    trainer = PyTorchTrainer(model, cfg, device=DEVICE, extra_metadata=extra_meta)
    summary = trainer.fit(tr_loader, va_loader, resume=False)
    return {"model": model, "trainer": trainer, "summary": summary, "mean": mean, "std": std}


# ==============================================================================
# 3. Validation threshold (filtered threshold_sel only)
# ==============================================================================
def calibrate_threshold(splits: Dict[str, Any], model: torch.nn.Module) -> Dict[str, Any]:
    """Score the filtered validation split, freeze the threshold on filtered threshold_sel only."""
    X_va, y_va, meta_va = splits["X_va"], splits["y_va"], splits["meta_va"]
    thr_mask = splits["thr_mask"]
    _assert_eval_mode(model)
    scores = _predict(model, X_va)

    pred_df = pd.DataFrame(
        {
            "sample_idx": meta_va["sample_idx"].to_numpy(dtype=np.int64),
            "image_id": meta_va["image_id"].astype(str).to_numpy(),
            "split": "validation",
            "label_a": y_va,
            "label_b": meta_va["label_b"].to_numpy(dtype=np.int64),
            "generator_name": meta_va["generator_name"].astype(str).to_numpy(),
            "raw_score": scores,
        }
    )

    sel = pred_df[thr_mask]
    thr_info = select_threshold_on_validation(
        sel["label_a"].to_numpy(), sel["raw_score"].to_numpy(), split="validation", criterion="balanced_accuracy"
    )
    return {
        "threshold": float(thr_info["threshold"]),
        "thr_info": thr_info,
        "thr_mask": thr_mask,
        "scores": scores,
        "pred_df": pred_df,
    }


def save_validation_outputs(splits: Dict[str, Any], val: Dict[str, Any]) -> None:
    """Write validation_predictions.parquet, validation_results.json and frozen_threshold.json."""
    pred_df, thr = val["pred_df"], val["threshold"]
    thr_mask, thr_info = val["thr_mask"], val["thr_info"]
    sel = pred_df[thr_mask]
    atomic_write_parquet(pred_df, str(OUT_DIR / "validation_predictions.parquet"))

    eval_df = pred_df.rename(columns={"raw_score": "score"})
    y, s = pred_df["label_a"].to_numpy(), pred_df["raw_score"].to_numpy()
    results = {
        "experiment_id": LOGO_EXPERIMENT_ID,
        "held_out_generator": HELD_OUT_GENERATOR,
        "frozen_threshold": thr,
        "threshold_selection": {
            **thr_info,
            "partition": f"threshold_sel_{int(thr_mask.sum())}",
            "num_samples": int(thr_mask.sum()),
            "real": int((sel["label_a"] == 0).sum()),
            "ai": int((sel["label_a"] == 1).sum()),
            "held_out_generator_rows": int((sel["generator_name"] == HELD_OUT_GENERATOR).sum()),
            "generator_counts": sel["generator_name"].value_counts().to_dict(),
            "sample_ids": sorted(int(s) for s in sel["sample_idx"]),
            "selection_population_only": True,
        },
        "validation_protocol": {
            "early_stopping": "full filtered validation split (Midjourney removed), val_loss monitor",
            "reported_validation_metrics": "full filtered validation split at frozen threshold",
            "threshold": "threshold_sel partition only (filtered), balanced-accuracy criterion",
            "test_touched": False,
        },
        "metrics": _population_metrics(y, s, thr),
        "metrics_threshold_sel": _population_metrics(
            sel["label_a"].to_numpy(), sel["raw_score"].to_numpy(), thr
        ),
        "roc_auc_full_validation": float(roc_auc_score(y, s)),
        "per_generator": analyze_by_generator(eval_df, thr),
        "real_vs_ai": analyze_real_vs_ai(eval_df, thr),
    }
    atomic_write_json(results, str(OUT_DIR / "validation_results.json"))
    atomic_write_json(
        {
            "experiment_id": LOGO_EXPERIMENT_ID,
            "held_out_generator": HELD_OUT_GENERATOR,
            "frozen_threshold": thr,
            "criterion": thr_info["criterion"],
            "partition": f"threshold_sel_{int(thr_mask.sum())}",
            "validation_criterion_value": thr_info["validation_criterion_value"],
            "num_samples": int(thr_mask.sum()),
        },
        str(OUT_DIR / "frozen_threshold.json"),
    )


# ==============================================================================
# 4. Test evaluation (full official test split, frozen threshold)
# ==============================================================================
def load_shared_all111(split: str, feature_names: Sequence[str], cache_dir: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Path]:
    """Load a split's features by column-slicing an EXISTING shared all-111 cache.

    Strictly read-only: the cache files must already exist and are verified
    (schema fingerprint, canonical column set, split tag, sample-count identity).
    Nothing is extracted or written — feature extraction would require writing a
    new shared cache file outside this experiment's folder.
    """
    npz_path = Path(cache_dir) / f"forensic_{split}_r256_all111.npz"
    json_path = Path(cache_dir) / f"forensic_{split}_r256_all111.json"
    if not (npz_path.is_file() and json_path.is_file()):
        raise FileNotFoundError(
            f"Missing existing shared all-111 cache for split '{split}': {npz_path}. "
            "This experiment is read-only with respect to feature caches."
        )
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    order = list(meta.get("column_features") or meta.get("feature_names") or [])
    if meta.get("split") != split or meta.get("resolution") != 256:
        raise RuntimeError(f"Unexpected cache metadata in {json_path}: split={meta.get('split')}.")
    if len(order) != 111 or not set(feature_names).issubset(set(order)):
        raise RuntimeError(f"Cache {npz_path} does not hold the expected 111 canonical columns.")
    verify_cache_schema(meta.get("schema_fingerprint"), order, context=f"shared all111 cache ({split})")
    loaded = np.load(npz_path, allow_pickle=False)
    idx = [order.index(n) for n in feature_names]
    X = loaded["X"][:, idx].astype(np.float32)
    meta_df = pd.DataFrame(
        {
            "sample_idx": loaded["sample_idx"].astype(np.int64),
            "image_id": loaded["image_id"].astype(str),
            "label_a": loaded["label_a"].astype(np.int64),
            "label_b": loaded["label_b"].astype(np.int64),
            "generator_name": loaded["generator_name"].astype(str),
            "split": split,
        }
    )
    if int(meta["num_samples"]) != len(meta_df) or len(X) != len(meta_df):
        raise RuntimeError(f"Cache row count mismatch in {npz_path}.")
    return X, meta_df["label_a"].to_numpy(), meta_df, npz_path


def evaluate_test(model: torch.nn.Module, thr: float, feature_names: Sequence[str]) -> Dict[str, Any]:
    X_te, y_te, meta_te, cache_path = load_shared_all111("test", feature_names, PHASE7_TEST_FEATURE_CACHE)
    gen = meta_te["generator_name"].astype(str).to_numpy()
    if len(y_te) != 45000:
        raise RuntimeError(f"Expected 45,000 test rows, got {len(y_te)}.")
    if not set(gen) <= {REAL_GENERATOR, *SEEN_GENERATORS, HELD_OUT_GENERATOR}:
        raise RuntimeError(f"Unexpected test generator labels: {set(gen)}")

    _assert_eval_mode(model)
    scores = _predict(model, X_te)
    pred_df = pd.DataFrame(
        {
            "sample_idx": meta_te["sample_idx"].to_numpy(dtype=np.int64),
            "image_id": meta_te["image_id"].astype(str).to_numpy(),
            "split": "test",
            "label_a": y_te,
            "label_b": meta_te["label_b"].to_numpy(dtype=np.int64),
            "generator_name": gen,
            "raw_score": scores,
        }
    )
    atomic_write_parquet(pred_df, str(OUT_DIR / "test_predictions.parquet"))
    df = pred_df.rename(columns={"raw_score": "score"})

    # (a) Unseen generator vs Real
    unseen = _per_generator_vs_real(df, thr, (HELD_OUT_GENERATOR,))[0]

    # (b) Seen generators + Real specificity
    seen = _per_generator_vs_real(df, thr, SEEN_GENERATORS)
    real = df[df["label_a"] == 0]
    real_spec = float((real["score"].to_numpy() < thr).mean())
    real_rec = {
        "generator": REAL_GENERATOR,
        "n": int(len(real)),
        "specificity": real_spec,
        "fpr": 1.0 - real_spec,
        "mean_score": float(real["score"].mean()),
        "median_score": float(np.median(real["score"])),
        "score_q95": float(np.percentile(real["score"], 95)),
        "score_q99": float(np.percentile(real["score"], 99)),
    }
    seen_pool = df[(df["generator_name"].isin(SEEN_GENERATORS)) | (df["label_a"] == 0)]
    seen_agg = _population_metrics(seen_pool["label_a"].to_numpy(), seen_pool["score"].to_numpy(), thr)
    seen_agg["recall"] = float((seen_pool.loc[seen_pool["label_a"] == 1, "score"] >= thr).mean())
    seen_agg["specificity"] = real_spec
    seen_agg["per_generator_mean_roc_auc"] = float(np.mean([r["roc_auc_vs_real"] for r in seen]))
    seen_agg["per_generator_min_roc_auc"] = float(np.min([r["roc_auc_vs_real"] for r in seen]))
    seen_agg["per_generator_mean_recall"] = float(np.mean([r["recall"] for r in seen]))
    seen_agg["per_generator_min_recall"] = float(np.min([r["recall"] for r in seen]))

    # (c) Overall
    overall = _population_metrics(df["label_a"].to_numpy(), df["score"].to_numpy(), thr)
    overall["specificity"] = real_spec
    overall["ai_prevalence"] = float((df["label_a"] == 1).mean())

    all_gen = _per_generator_vs_real(df, thr, (*SEEN_GENERATORS, HELD_OUT_GENERATOR))
    for r in all_gen:
        r["seen_in_training"] = r["generator"] in SEEN_GENERATORS
    pd.DataFrame(all_gen).to_csv(OUT_DIR / "per_generator_metrics.csv", index=False)

    metrics = {
        "experiment_id": LOGO_EXPERIMENT_ID,
        "split": "test",
        "held_out_generator": HELD_OUT_GENERATOR,
        "frozen_threshold": thr,
        "threshold_partition": "threshold_sel (Midjourney removed)",
        "num_samples": int(len(df)),
        "test_feature_source": {"cache_npz": str(cache_path.relative_to(PROJECT_ROOT)),
                                "cache_npz_sha256": _sha256(cache_path)},
        "a_unseen_generator": unseen,
        "b_seen_generators": {"per_generator": seen, "aggregate": seen_agg, "real": real_rec},
        "c_overall": overall,
        "per_generator_all": all_gen,
        "real_vs_ai": analyze_real_vs_ai(df, thr),
        "error_analysis": analyze_errors(df, thr),
    }
    atomic_write_json(metrics, str(OUT_DIR / "test_metrics.json"))

    plots = OUT_DIR / "plots"
    y, s = df["label_a"].to_numpy(), df["score"].to_numpy()
    plot_roc_curve(y, s, overall["roc_auc"], str(plots / "test_roc_curve.png"), title=f"{LOGO_EXPERIMENT_ID} (test ROC)")
    plot_pr_curve(y, s, overall["pr_auc"], str(plots / "test_pr_curve.png"), title=f"{LOGO_EXPERIMENT_ID} (test PR)")
    plot_confusion_matrix(overall["confusion_matrix"]["matrix"], str(plots / "test_confusion_matrix.png"),
                          title=f"{LOGO_EXPERIMENT_ID} (test CM)")
    plot_score_distribution(y, s, thr, str(plots / "test_score_distribution.png"),
                            title=f"{LOGO_EXPERIMENT_ID} (test scores)")
    mj = df[df["generator_name"] == HELD_OUT_GENERATOR]
    y_mj = np.concatenate([np.zeros(len(real)), np.ones(len(mj))]).astype(np.int64)
    s_mj = np.concatenate([real["score"].to_numpy(), mj["score"].to_numpy()])
    plot_roc_curve(y_mj, s_mj, unseen["roc_auc_vs_real"], str(plots / "test_roc_unseen_midjourney_vs_real.png"),
                   title=f"{LOGO_EXPERIMENT_ID} (Midjourney vs Real)")
    plot_pr_curve(y_mj, s_mj, unseen["pr_auc_vs_real"], str(plots / "test_pr_unseen_midjourney_vs_real.png"),
                  title=f"{LOGO_EXPERIMENT_ID} (Midjourney vs Real)")
    return metrics


# ==============================================================================
# 5. Side-by-side comparison
# ==============================================================================
def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def build_comparison(logo_test: Dict[str, Any], logo_val: Dict[str, Any], logo_meta: Dict[str, Any],
                     baseline: Dict[str, Any]) -> Dict[str, Any]:
    """Side-by-side table: baseline (all 5 generators) vs LOGO (Midjourney held out).

    Baseline numbers come from the existing Phase 7 test evaluation (frozen threshold
    0.7944972417902025) and are re-derived from its prediction table here.
    """
    bp = baseline["predictions"]
    bthr = float(baseline["phase7"]["threshold"])
    bdf = bp.rename(columns={"raw_score": "score"})
    b_unseen = _per_generator_vs_real(bdf, bthr, (HELD_OUT_GENERATOR,))[0]
    b_seen = _per_generator_vs_real(bdf, bthr, SEEN_GENERATORS)
    b_real = bdf[bdf["label_a"] == 0]
    b_real_spec = float((b_real["score"] < bthr).mean())
    b_seen_pool = bdf[(bdf["generator_name"].isin(SEEN_GENERATORS)) | (bdf["label_a"] == 0)]
    b_seen_agg = _population_metrics(b_seen_pool["label_a"].to_numpy(), b_seen_pool["score"].to_numpy(), bthr)
    b_seen_agg["recall"] = float((b_seen_pool.loc[b_seen_pool["label_a"] == 1, "score"] >= bthr).mean())
    b_seen_agg["specificity"] = b_real_spec
    b_overall = _population_metrics(bdf["label_a"].to_numpy(), bdf["score"].to_numpy(), bthr)
    b_overall["specificity"] = b_real_spec

    rows: List[Dict[str, Any]] = []

    def add(section: str, metric: str, b: Any, l: Any) -> None:
        delta = None
        if isinstance(b, (int, float)) and isinstance(l, (int, float)) and not isinstance(b, bool):
            delta = float(l) - float(b)
        rows.append({"section": section, "metric": metric, "baseline_all5": b, "logo_no_midjourney": l, "delta": delta})

    add("Protocol", "Frozen threshold", bthr, logo_test["frozen_threshold"])
    add("Protocol", "Threshold calibration split", "threshold_sel (2,700, all 5 generators)",
        f"threshold_sel ({logo_val['threshold_selection']['num_samples']}, Midjourney removed)")
    add("Protocol", "Training rows", int(baseline["metadata"]["train_samples"]), int(logo_meta["train_samples"]))
    add("Protocol", "Training AI rows", int(baseline["metadata"]["train_ai_count"]), int(logo_meta["train_ai_count"]))
    add("Protocol", "Training Real rows", int(baseline["metadata"]["train_real_count"]), int(logo_meta["train_real_count"]))
    add("Protocol", "Early-stopping epoch (best val loss)", int(baseline["metadata"]["train_summary"]["best_epoch"]),
        int(logo_meta["train_summary"]["best_epoch"]))
    add("Protocol", "Epochs run", int(baseline["metadata"]["train_summary"]["epochs_run"]),
        int(logo_meta["train_summary"]["epochs_run"]))
    add("Protocol", "Full filtered validation ROC-AUC", float(baseline["full_val_auc"]),
        logo_val["roc_auc_full_validation"])

    u, bu = logo_test["a_unseen_generator"], b_unseen
    add("(a) Unseen generator: Midjourney vs Real", "Recall @ frozen threshold", bu["recall"], u["recall"])
    add("(a) Unseen generator: Midjourney vs Real", "ROC-AUC", bu["roc_auc_vs_real"], u["roc_auc_vs_real"])
    add("(a) Unseen generator: Midjourney vs Real", "PR-AUC", bu["pr_auc_vs_real"], u["pr_auc_vs_real"])
    add("(a) Unseen generator: Midjourney vs Real", "TPR @ 1% FPR", bu["tpr_at_1pct_fpr"], u["tpr_at_1pct_fpr"])
    add("(a) Unseen generator: Midjourney vs Real", "TPR @ 5% FPR", bu["tpr_at_5pct_fpr"], u["tpr_at_5pct_fpr"])
    add("(a) Unseen generator: Midjourney vs Real", "Mean score (Midjourney)", bu["mean_score"], u["mean_score"])

    for g, bg, lg in zip(SEEN_GENERATORS, b_seen, logo_test["b_seen_generators"]["per_generator"]):
        add(f"(b) Seen generator: {g} vs Real", "Recall @ frozen threshold", bg["recall"], lg["recall"])
        add(f"(b) Seen generator: {g} vs Real", "ROC-AUC", bg["roc_auc_vs_real"], lg["roc_auc_vs_real"])
    sa, bsa = logo_test["b_seen_generators"]["aggregate"], b_seen_agg
    add("(b) Seen generators (4 pooled) vs Real", "Recall @ frozen threshold", bsa["recall"], sa["recall"])
    add("(b) Seen generators (4 pooled) vs Real", "ROC-AUC", bsa["roc_auc"], sa["roc_auc"])
    add("(b) Seen generators (4 pooled) vs Real", "PR-AUC", bsa["pr_auc"], sa["pr_auc"])
    add("(b) Seen generators (4 pooled) vs Real", "Mean per-generator ROC-AUC", float(np.mean([r["roc_auc_vs_real"] for r in b_seen])),
        sa["per_generator_mean_roc_auc"])
    add("(b) Seen generators (4 pooled) vs Real", "Worst per-generator ROC-AUC", float(np.min([r["roc_auc_vs_real"] for r in b_seen])),
        sa["per_generator_min_roc_auc"])
    add("(b) Real specificity", "Specificity @ frozen threshold", b_real_spec, logo_test["b_seen_generators"]["real"]["specificity"])

    o, bo = logo_test["c_overall"], b_overall
    for k, name in (("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("roc_auc", "ROC-AUC"),
                    ("pr_auc", "PR-AUC"), ("f1_score", "F1"), ("precision", "Precision"), ("recall", "AI recall"),
                    ("tpr_at_1pct_fpr", "TPR @ 1% FPR"), ("tpr_at_5pct_fpr", "TPR @ 5% FPR")):
        add("(c) Overall test (45,000)", name, bo[k], o[k])

    # Paired bootstrap on the Midjourney-vs-Real ROC-AUC difference (descriptive only)
    rng = np.random.default_rng(42)
    real_scores = b_real["score"].to_numpy()
    mj_b = bdf.loc[bdf["generator_name"] == HELD_OUT_GENERATOR, "score"].to_numpy()
    mj_l = logo_test_pred_scores(logo_test)
    diffs = []
    n_r, n_m = len(real_scores), len(mj_b)
    for _ in range(2000):
        ri = rng.integers(0, n_r, n_r)
        mi = rng.integers(0, n_m, n_m)
        y = np.concatenate([np.zeros(n_r, dtype=np.int64), np.ones(n_m, dtype=np.int64)])
        a = roc_auc_score(y, np.concatenate([real_scores[ri], mj_b[mi]]))
        b = roc_auc_score(y, np.concatenate([real_scores[ri], mj_l[mi]]))
        diffs.append(b - a)
    diffs_arr = np.asarray(diffs)
    bootstrap = {
        "statistic": "LOGO minus baseline ROC-AUC on Midjourney vs Real test images",
        "observed_difference": float(u["roc_auc_vs_real"] - bu["roc_auc_vs_real"]),
        "ci95_percentile": [float(np.percentile(diffs_arr, 2.5)), float(np.percentile(diffs_arr, 97.5))],
        "n_bootstrap": 2000,
        "seed": 42,
        "note": "Descriptive only; paired over the shared Real test images and the Midjourney test images.",
    }

    comparison = {
        "baseline": {
            "experiment_id": BASELINE_EXPERIMENT_ID,
            "training_generators": ["SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"],
            "frozen_threshold": bthr,
            "threshold_source": "outputs/phase7_test_evaluation_v1 (threshold_sel_2700, all generators)",
            "test_predictions": str(BASELINE_TEST_PREDICTIONS.relative_to(PROJECT_ROOT)),
        },
        "logo": {
            "experiment_id": LOGO_EXPERIMENT_ID,
            "training_generators": list(SEEN_GENERATORS),
            "held_out_generator": HELD_OUT_GENERATOR,
            "frozen_threshold": logo_test["frozen_threshold"],
        },
        "rows": rows,
        "bootstrap_midjourney_auc_difference": bootstrap,
    }
    atomic_write_json(comparison, str(OUT_DIR / "comparison_baseline_vs_logo.json"))
    pd.DataFrame(rows).to_csv(OUT_DIR / "comparison_baseline_vs_logo.csv", index=False)
    return comparison


_LOGO_TEST_SCORES: Dict[str, np.ndarray] = {}


def logo_test_pred_scores(_logo_test: Dict[str, Any]) -> np.ndarray:
    return _LOGO_TEST_SCORES["midjourney"]


def print_comparison(comparison: Dict[str, Any]) -> str:
    rows = comparison["rows"]
    w1 = max(len(r["section"]) for r in rows)
    w2 = max(len(r["metric"]) for r in rows)
    lines = []
    lines.append("")
    lines.append("=" * (w1 + w2 + 52))
    lines.append("TinyMLP-Small (b111, r256, f100) — Baseline (all 5 generators) vs LOGO (Midjourney held out)")
    lines.append("=" * (w1 + w2 + 52))
    lines.append(f"{'Section':<{w1}}  {'Metric':<{w2}}  {'Baseline':>11}  {'LOGO':>11}  {'Δ (LOGO−Base)':>14}")
    lines.append("-" * (w1 + w2 + 52))
    last = None
    for r in rows:
        if last is not None and r["section"] != last:
            lines.append("-" * (w1 + w2 + 52))
        last = r["section"]
        b, l, d = r["baseline_all5"], r["logo_no_midjourney"], r["delta"]
        b_s = b if isinstance(b, str) else _fmt(b)
        l_s = l if isinstance(l, str) else _fmt(l)
        d_s = "—" if d is None else f"{d:+.4f}"
        lines.append(f"{r['section']:<{w1}}  {r['metric']:<{w2}}  {b_s:>11}  {l_s:>11}  {d_s:>14}")
    lines.append("-" * (w1 + w2 + 52))
    bs = comparison["bootstrap_midjourney_auc_difference"]
    lines.append(
        f"Midjourney-vs-Real ROC-AUC difference (LOGO − baseline): {bs['observed_difference']:+.4f} "
        f"(95% percentile paired bootstrap [{bs['ci95_percentile'][0]:+.4f}, {bs['ci95_percentile'][1]:+.4f}], "
        f"n={bs['n_bootstrap']}, descriptive only)"
    )
    lines.append("=" * (w1 + w2 + 52))
    text = "\n".join(lines)
    print(text)
    with open(OUT_DIR / "comparison_table.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text


# ==============================================================================
# Main
# ==============================================================================
def _load_logo_model(splits: Dict[str, Any]) -> torch.nn.Module:
    """Rebuild TinyMLP from the saved best checkpoint (no re-training)."""
    cfg = splits["config"]
    model = build_model(cfg, input_dim=len(splits["feature_names"]))
    ckpt = torch.load(OUT_DIR / "run" / "checkpoints" / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    if list(ckpt["extra_metadata"]["feature_names"]) != list(splits["feature_names"]):
        raise RuntimeError("Checkpoint feature order disagrees with the split definition.")
    # train() must be called BEFORE load_state_dict: loading resets BatchNorm's
    # num_batches_tracked to the checkpoint value (39), and if the module were still in
    # train mode at that point BatchNorm would report training=True / track_running_stats
    # per batch statistics on the next forward pass instead of the stored running stats.
    model.train()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model.requires_grad_(False)
    return model


def _assert_eval_mode(model: torch.nn.Module) -> None:
    """Forward passes must use stored BatchNorm running statistics, never batch statistics."""
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.BatchNorm1d) and mod.training:
            raise RuntimeError(f"BatchNorm module '{name}' is in training mode during inference.")


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_final_metadata(splits: Dict[str, Any], val_results: Dict[str, Any], elapsed: float) -> None:
    """Assemble experiment_metadata.json + seeds.json from the saved stage artifacts."""
    cfg = splits["config"]
    train_meta_path = OUT_DIR / "train_summary.json"
    train_summary = _load_json(train_meta_path)
    if train_summary is None:
        raise FileNotFoundError(f"Missing {train_meta_path}; the training stage did not complete.")
    ckpt_best = OUT_DIR / "run" / "checkpoints" / "best_checkpoint.pt"
    ckpt_last = OUT_DIR / "run" / "checkpoints" / "last_checkpoint.pt"
    scaler_path = OUT_DIR / "scaler.json"
    meta = {
        "experiment_id": LOGO_EXPERIMENT_ID,
        "status": "completed",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "duration_sec_training_and_validation": round(elapsed, 3),
        "held_out_generator": HELD_OUT_GENERATOR,
        "train_samples": int(len(splits["y_tr"])),
        "train_real_count": int((splits["y_tr"] == 0).sum()),
        "train_ai_count": int((splits["y_tr"] == 1).sum()),
        "val_samples": int(len(splits["y_va"])),
        "threshold_sel_samples": int(splits["thr_mask"].sum()),
        "feature_count": len(splits["feature_names"]),
        "frozen_threshold": float(val_results["frozen_threshold"]),
        "val_roc_auc": float(val_results["roc_auc_full_validation"]),
        "val_balanced_accuracy": float(val_results["metrics"]["balanced_accuracy"]),
        "val_pr_auc": float(val_results["metrics"]["pr_auc"]),
        "val_f1_score": float(val_results["metrics"]["f1_score"]),
        "val_roc_auc_threshold_sel": float(val_results["metrics_threshold_sel"]["roc_auc"]),
        "train_summary": train_summary,
        "checkpoints": {
            "best": {"path": str(ckpt_best.relative_to(PROJECT_ROOT)), "sha256": _sha256(ckpt_best)},
            "last": {"path": str(ckpt_last.relative_to(PROJECT_ROOT)), "sha256": _sha256(ckpt_last)},
        },
        "scaler": {"path": str(scaler_path.relative_to(PROJECT_ROOT)), "sha256": _sha256(scaler_path)},
        "environment": {
            "device": DEVICE,
            "cpu_threads": THREADS,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "software_versions": get_software_versions(),
        },
        "config": cfg.to_dict(),
    }
    atomic_write_json(meta, str(OUT_DIR / "experiment_metadata.json"))
    atomic_write_json(
        {
            "experiment_id": LOGO_EXPERIMENT_ID,
            "torch_initial_seed": BASELINE_CONFIG["seed"],
            "numpy_seed": BASELINE_CONFIG["seed"],
            "python_seed": BASELINE_CONFIG["seed"],
            "dataloader_generator_seed": BASELINE_CONFIG["seed"],
            "validation_partition_seed": BASELINE_CONFIG["seed"],
        },
        str(OUT_DIR / "seeds.json"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LOGO Midjourney experiment for TinyMLP-Small.")
    parser.add_argument("--compare-only", action="store_true",
                        help="Rebuild the comparison table from existing outputs; train nothing.")
    parser.add_argument("--reuse-checkpoint", action="store_true",
                        help="Load run/checkpoints/best_checkpoint.pt instead of training an existing "
                             "checkpoint from scratch (used after a post-training failure).")
    args = parser.parse_args()

    configure_cpu_threads(THREADS)
    t_start = time.perf_counter()

    baseline = _load_baseline()
    _assert_baseline_consistent(baseline)
    print(f"[LOGO] Baseline '{BASELINE_EXPERIMENT_ID}' artifacts verified (config, metadata, Phase 7 metrics).")

    if args.compare_only:
        meta = _load_json(OUT_DIR / "experiment_metadata.json")
        val_results = _load_json(OUT_DIR / "validation_results.json")
        test_metrics = _load_json(OUT_DIR / "test_metrics.json")
        if meta is None or val_results is None or test_metrics is None:
            raise FileNotFoundError("--compare-only requires experiment_metadata.json, "
                                    "validation_results.json and test_metrics.json in this folder.")
    else:
        _seed_everything(BASELINE_CONFIG["seed"])
        splits = build_splits(seed=BASELINE_CONFIG["seed"])
        sd = splits["split_definition"]
        print(
            f"[LOGO] Train rows={sd['train']['rows_after']} (real={sd['train']['real']}, ai={sd['train']['ai']}; "
            f"removed Midjourney={sd['train']['rows_removed_midjourney']}) | "
            f"Val rows={sd['validation']['rows_after']} | "
            f"threshold_sel={sd['validation']['partitions_after']['threshold_sel']}"
        )
        atomic_write_json(sd, str(OUT_DIR / "split_definition.json"))

        if args.reuse_checkpoint:
            print("[LOGO] Reusing run/checkpoints/best_checkpoint.pt; no training performed.")
            model = _load_logo_model(splits)
            if not (OUT_DIR / "scaler.json").is_file():
                raise FileNotFoundError("Reusing a checkpoint requires the existing scaler.json artifact.")
        else:
            trained = train(splits)
            model = trained["model"]
            atomic_write_json(trained["summary"], str(OUT_DIR / "train_summary.json"))
            atomic_write_json(
                {
                    "type": "standardization (mean/std, ddof=0) — equivalent to StandardScaler",
                    "fit_split": "train (Midjourney removed)",
                    "num_samples_fit": int(len(splits["y_tr"])),
                    "feature_names": splits["feature_names"],
                    "mean": [float(v) for v in trained["mean"]],
                    "std": [float(v) for v in trained["std"]],
                    "note": "The TinyMLP checkpoint stores these values in feature_mean/feature_std buffers "
                            "(std < 1e-6 replaced by 1.0, as in TinyMLP.set_normalization).",
                },
                str(OUT_DIR / "scaler.json"),
            )

        val = calibrate_threshold(splits, model)
        save_validation_outputs(splits, val)
        val_results = _load_json(OUT_DIR / "validation_results.json")
        print(f"[LOGO] Frozen threshold (filtered threshold_sel) = {val['threshold']:.6f}")

        test_metrics = evaluate_test(model, val["threshold"], splits["feature_names"])
        write_final_metadata(splits, val_results, time.perf_counter() - t_start)
        plot_training_curves(
            json.load(open(OUT_DIR / "run" / "training_history.json", encoding="utf-8")),
            str(OUT_DIR / "plots" / "training_loss_curves.png"),
        )

    _LOGO_TEST_SCORES["midjourney"] = pd.read_parquet(OUT_DIR / "test_predictions.parquet").query(
        "generator_name == @HELD_OUT_GENERATOR"
    )["raw_score"].to_numpy()
    comparison = build_comparison(test_metrics, val_results, meta, baseline)
    print_comparison(comparison)


if __name__ == "__main__":
    main()
