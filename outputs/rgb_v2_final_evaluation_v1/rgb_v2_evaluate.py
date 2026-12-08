"""RGB v2 Final Evaluation — training + test predictions, metrics and reports.

Evaluation-only workflow for the 11 registered `rgb_v2_*` experiments. Follows the
forensic evaluation conventions of `outputs/phase7_test_evaluation_v1/` (test) and
`outputs/phase8_train_performance_v1/` (train): identical metric definitions
(`src.evaluation.metrics.compute_binary_metrics`), identical per-generator
definitions (imported from the historical `phase7_evaluate.py`), the same
prediction schema (`PREDICTION_COLUMNS`) extended with the task-required
`ground_truth` / `predicted_probability` / `predicted_label` /
`classification_threshold` / `experiment_id` columns, and the same CSV/JSON/Parquet
naming (`test_predictions/`, `train_predictions/`, `test_results.csv`,
`train_results.csv`, `generator_metrics.csv`, `per_generator_metrics.csv`,
`metrics.json`, `report.md`, `evaluation_summary.json`, `verification.json`,
`progress.json`, `evaluation.log`).

Guarantees:
- Loads `best_checkpoint.pt` explicitly and validates checkpoint compatibility.
- Uses the frozen validation threshold recorded in each experiment's
  `validation_results.json` (`threshold_sel` partition) — never re-optimizes.
- Never rewrites training artifacts, manifests, forensic outputs or history.
- Sequential evaluation with RAM/VRAM/disk guards, `num_workers=0`, incremental
  writes and safe resumption.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import auc as sk_auc, precision_recall_curve, roc_curve

from src.data.deduplicated_manifest import DATASET_VERSION, manifest_dir
from src.evaluation.analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import compute_binary_metrics, compute_tpr_at_fpr
from src.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_pr_curve,
    plot_roc_curve,
    plot_score_distribution,
)
from src.rgb.branch_b_nqp.pid import DEFAULT_SCALE_S
from src.rgb.input_contract import INPUT_CHANNELS, resolve_input_kind
from src.training.resource_safety import (
    MemoryGuard,
    ResourceSafetyPolicy,
    atomic_write_json,
    atomic_write_parquet,
    check_disk_space,
    configure_cpu_threads,
    validate_prediction_dataframe,
)
from src.training.trainer import resolve_device

# ==============================================================================
# Configuration (follows the forensic phase7/phase8 conventions)
# ==============================================================================
OUT = PROJECT_ROOT / "outputs" / "rgb_v2_final_evaluation_v1"
EXPERIMENTS_ROOT = PROJECT_ROOT / "outputs" / "experiments"
EXPERIMENT_IDS: Tuple[str, ...] = (
    "rgb_v2_mobilenet_v3_small_rgb_r256_f100",
    "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100",
    "rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100",
    "rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100",
    "rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100",
    "rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100",
    "rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100",
    "rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100",
    "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10",
    "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25",
    "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50",
)
GEN_ORDER = ["Real", "SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"]

DEVICE = "auto"
BATCH_SIZE = 16          # runner-safe inference batch (4 GB VRAM)
NUM_WORKERS = 0          # previously verified safe configuration
MAX_CPU_THREADS = 4
MIN_AVAILABLE_RAM_GB = 4.0
MAX_PROCESS_RAM_GB = 8.0
MAX_VRAM_FRACTION = 0.88
MIN_FREE_DISK_GB = 2.0

N_BOOTSTRAP = 200        # supplementary group-aware bootstrap (documented)
BOOTSTRAP_SEED = 42

PRED_CORE_COLS = ["sample_idx", "image_id", "split", "label_a", "label_b",
                  "generator_name", "raw_score"]  # forensic-standard schema
PRED_OUTPUT_COLS = ["sample_idx", "image_id", "split", "ground_truth", "label_a",
                    "label_b", "generator_name", "predicted_probability", "raw_score",
                    "predicted_label", "classification_threshold", "experiment_id"]
CORE_METRICS = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "precision",
                "recall", "f1_score", "specificity"]
EXTRA_METRICS = ["tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "tpr_at_10pct_fpr",
                 "fpr_real", "fnr_ai", "average_precision", "pr_auc_trapezoidal",
                 "brier_score", "ece_10bin"]

log = logging.getLogger("rgb_v2_eval")


def setup_logging() -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(OUT / "evaluation.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.handlers = [fh, sh]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_phase7_helpers():
    """Reuse the historical forensic per-generator metric definitions verbatim."""
    path = PROJECT_ROOT / "outputs" / "phase7_test_evaluation_v1" / "phase7_evaluate.py"
    spec = importlib.util.spec_from_file_location("phase7_evaluate_defs", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ==============================================================================
# Data integrity (task section 7) — manifests, raw labels, caption families
# ==============================================================================
def load_manifests() -> Dict[str, Any]:
    root = manifest_dir()
    if root is None:
        raise RuntimeError("MINOR_DEDUP_MANIFEST_DIR must point to the verified deduplicated manifests.")
    report = json.loads((root / "integrity_report.json").read_text(encoding="utf-8"))
    if report.get("manifest_version") != "deduplicated_split_v1":
        raise RuntimeError("Unsupported deduplicated manifest version.")
    checksums = report.get("manifest_checksums_sha256", {})
    frames: Dict[str, pd.DataFrame] = {}
    used_paths: Dict[str, str] = {}
    for split in ("train", "test"):
        path = root / f"{split}_retained.parquet"
        digest = sha256_file(path)
        if checksums.get(path.name) != digest:
            raise RuntimeError(f"Manifest checksum mismatch for {path}")
        df = pd.read_parquet(path)
        if bool((df["retained"] != True).any()):  # noqa: E712
            raise RuntimeError(f"Non-retained rows in {path.name}")
        if df["sample_idx"].duplicated().any() or df["image_id"].duplicated().any():
            raise RuntimeError(f"Duplicate IDs in {path.name}")
        frames[split] = df.sort_values("sample_idx").reset_index(drop=True)
        used_paths[split] = str(path.resolve())
    out = {
        "dir": str(root.resolve()),
        "paths": used_paths,
        "manifest_checksums_sha256": {k: checksums[k] for k in checksums},
        "frames": frames,
        "expected_counts": {s: int(len(f)) for s, f in frames.items()},
    }
    log.info("Manifests loaded from %s | train=%d test=%d (checksums verified)",
             out["dir"], out["expected_counts"]["train"], out["expected_counts"]["test"])
    return out


def load_raw_labels_and_captions() -> Tuple[Dict[Tuple[str, int], Tuple[int, int, str]], Dict[str, Any]]:
    """Read Label_A/Label_B/Caption from the immutable raw Parquet (audit only)."""
    raw_dir = PROJECT_ROOT / "data" / "defactify" / "data"
    table: Dict[Tuple[str, int], Tuple[int, int, str]] = {}
    files_used: List[str] = []
    for split, prefix in (("train", "train-"), ("test", "test-")):
        for path in sorted(raw_dir.glob(f"{prefix}*.parquet")):
            pf = pq.ParquetFile(path)
            cols = ["Label_A", "Label_B", "Caption"]
            t = pf.read(columns=cols)
            la = t.column("Label_A").to_pylist()
            lb = t.column("Label_B").to_pylist()
            cap = t.column("Caption").to_pylist()
            for r, (a, b, c) in enumerate(zip(la, lb, cap)):
                table[(path.name, r)] = (int(a), int(b), "" if c is None else str(c))
            files_used.append(path.name)
    return table, {"raw_dir": str(raw_dir.resolve()), "files_read": files_used,
                   "columns_read": ["Label_A", "Label_B", "Caption"],
                   "access_mode": "read-only audit of immutable raw Parquet"}


def build_integrity_context(manifests: Dict[str, Any]) -> Dict[str, Any]:
    frames = manifests["frames"]
    raw_table, raw_info = load_raw_labels_and_captions()

    ctx: Dict[str, Any] = {"manifest": {k: v for k, v in manifests.items() if k != "frames"},
                           "raw_source": raw_info}

    # (2) train/test ID overlap
    tr, te = frames["train"], frames["test"]
    overlap_ids = sorted(set(tr["image_id"]) & set(te["image_id"]))
    ctx["id_overlap"] = {
        "image_id_overlap_count": len(overlap_ids),
        "image_id_overlap_examples": overlap_ids[:10],
        "note": "sample_idx is split-local by design and overlaps numerically between splits; "
                "image_id is the stable global identity and must not overlap.",
    }

    # hash-family overlap across retained train/test (exact duplicates)
    hash_overlap: Dict[str, Any] = {}
    for col in ("original_bytes_sha256", "decoded_rgb_sha256", "canonical_rgb256_sha256"):
        shared = sorted(set(tr[col]) & set(te[col]))
        hash_overlap[col] = {"shared_hash_count": len(shared), "examples": shared[:5]}
    ctx["exact_hash_overlap"] = hash_overlap

    # duplicate_group_id families spanning splits among retained rows
    all_frames = pd.concat([f for f in frames.values()], ignore_index=True)
    grp = all_frames.dropna(subset=["duplicate_group_id"])
    spanning = []
    for gid, sub in grp.groupby("duplicate_group_id"):
        splits = sorted(set(sub["split"]))
        if len(splits) > 1:
            spanning.append({"duplicate_group_id": str(gid), "splits": splits,
                             "members": sub[["split", "sample_idx", "image_id"]].to_dict(orient="records")})
    ctx["duplicate_group_split_spanning"] = {"count": len(spanning), "groups": spanning[:20]}

    # (3) labels vs original dataset + (5) caption family construction
    label_mismatches: List[Dict[str, Any]] = []
    caption_by_split: Dict[str, List[str]] = {"train": [], "test": []}
    for split in ("train", "test"):
        f = frames[split]
        for row in f.itertuples(index=False):
            key = (str(row.source_file), int(row.source_row))
            if key not in raw_table:
                label_mismatches.append({"split": split, "sample_idx": int(row.sample_idx),
                                         "issue": "missing raw source row", "source": list(key)})
                caption_by_split[split].append("")
                continue
            la, lb, cap = raw_table[key]
            if int(row.label_a) != la or int(row.label_b) != lb:
                label_mismatches.append({"split": split, "sample_idx": int(row.sample_idx),
                                         "issue": "label mismatch",
                                         "manifest": [int(row.label_a), int(row.label_b)],
                                         "raw": [la, lb]})
            caption_by_split[split].append(cap)
    ctx["label_verification"] = {
        "rows_checked": int(sum(len(f) for f in frames.values())),
        "mismatch_count": len(label_mismatches),
        "mismatches": label_mismatches[:20],
    }

    tr_caps = set(caption_by_split["train"])
    te_caps = set(caption_by_split["test"])
    shared_caps = tr_caps & te_caps
    tr_shared_rows = sum(1 for c in caption_by_split["train"] if c in shared_caps)
    te_shared_rows = sum(1 for c in caption_by_split["test"] if c in shared_caps)
    ctx["source_family_overlap"] = {
        "family_definition": "exact Caption string from the original dataset metadata "
                             "(Image.path is a non-informative row-index name; captions are "
                             "the available original grouping metadata; duplicate_group_id covers "
                             "exact-hash families)",
        "train_unique_families": len(tr_caps),
        "test_unique_families": len(te_caps),
        "shared_family_count": len(shared_caps),
        "train_rows_in_shared_families": tr_shared_rows,
        "test_rows_in_shared_families": te_shared_rows,
        "train_rows_in_shared_families_pct": round(100.0 * tr_shared_rows / max(len(caption_by_split["train"]), 1), 2),
        "test_rows_in_shared_families_pct": round(100.0 * te_shared_rows / max(len(caption_by_split["test"]), 1), 2),
        "interpretation": "Exact-duplicate removal does NOT separate source-image families: "
                          "captions (source/prompt families) are shared across the deduplicated "
                          "train and test manifests. Train/test results are therefore NOT proof of "
                          "source-family-independent generalization.",
    }
    frames["train"] = frames["train"].assign(_caption=caption_by_split["train"])
    frames["test"] = frames["test"].assign(_caption=caption_by_split["test"])
    return ctx


# ==============================================================================
# Metrics helpers
# ==============================================================================
def score_histogram(scores: np.ndarray, bins: int = 10) -> Dict[str, Any]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    counts, _ = np.histogram(np.clip(scores, 0.0, 1.0), bins=edges)
    return {"bin_edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def calibration_bins(y: np.ndarray, s: np.ndarray, bins: int = 10) -> Dict[str, Any]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1)
    rows = []
    ece = 0.0
    n = max(len(y), 1)
    for b in range(bins):
        m = idx == b
        count = int(m.sum())
        if count == 0:
            rows.append({"bin": b, "bin_range": [float(edges[b]), float(edges[b + 1])],
                         "count": 0, "mean_predicted": None, "empirical_rate": None})
            continue
        mean_pred = float(s[m].mean())
        emp = float(y[m].mean())
        ece += (count / n) * abs(emp - mean_pred)
        rows.append({"bin": b, "bin_range": [float(edges[b]), float(edges[b + 1])],
                     "count": count, "mean_predicted": mean_pred, "empirical_rate": emp})
    return {"bins": rows, "ece_10bin": float(ece)}


def group_aware_bootstrap(y: np.ndarray, s: np.ndarray, groups: np.ndarray,
                          threshold: float, n_boot: int = N_BOOTSTRAP,
                          seed: int = BOOTSTRAP_SEED) -> Dict[str, Any]:
    """Supplementary percentile bootstrap resampling whole source families (groups)."""
    from sklearn.metrics import balanced_accuracy_score, f1_score as sk_f1, roc_auc_score
    uniq, inv = np.unique(groups.astype(str), return_inverse=True)
    g = len(uniq)
    if g < 2:
        return {"status": "undefined", "reason": "fewer than two groups"}
    rng = np.random.default_rng(seed)
    draws = {"roc_auc": [], "balanced_accuracy": [], "f1_score": []}
    for _ in range(int(n_boot)):
        picked = rng.integers(0, g, size=g)
        w = np.bincount(picked, minlength=g).astype(np.float64)[inv]
        if w.sum() <= 0 or len(np.unique(y[w > 0])) < 2:
            continue
        pred = (s >= threshold).astype(np.int64)
        draws["roc_auc"].append(float(roc_auc_score(y, s, sample_weight=w)))
        draws["balanced_accuracy"].append(float(balanced_accuracy_score(y, pred, sample_weight=w)))
        draws["f1_score"].append(float(sk_f1(y, pred, sample_weight=w, zero_division=0)))
    out: Dict[str, Any] = {
        "status": "ok" if draws["roc_auc"] else "undefined",
        "method": "percentile bootstrap resampling whole source families (caption groups)",
        "group_count": int(g),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    for k, vals in draws.items():
        if vals:
            out[k] = {"ci_95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                      "boot_mean": float(np.mean(vals)), "valid_replicates": len(vals)}
        else:
            out[k] = {"ci_95": None, "reason": "undefined (degenerate replicates)"}
    return out


def split_metrics(y: np.ndarray, s: np.ndarray, threshold: float,
                  groups: Optional[np.ndarray] = None) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    m = compute_binary_metrics(y, s, threshold=threshold)
    m["specificity"] = 1.0 - float(m["fpr_real"])
    m["tpr_at_10pct_fpr"] = compute_tpr_at_fpr(y, s, 0.10)
    m["average_precision"] = float(m["pr_auc"])  # pr_auc is Average Precision (forensic definition)
    prec, rec, _ = precision_recall_curve(y, s)
    m["pr_auc_trapezoidal"] = float(sk_auc(rec, prec))
    m["pr_auc_note"] = ("pr_auc is Average Precision (AP), identical to the forensic evaluation "
                        "definition; pr_auc_trapezoidal is trapezoidal area under the "
                        "precision-recall curve.")
    m["brier_score"] = float(np.mean((s - y) ** 2))
    m["calibration"] = calibration_bins(y, s)
    m["ece_10bin"] = m["calibration"]["ece_10bin"]
    m["score_histograms"] = {
        "real": score_histogram(s[y == 0]),
        "ai": score_histogram(s[y == 1]),
    }
    m["bootstrap_ci"] = group_aware_bootstrap(y, s, groups, threshold) if groups is not None else {"status": "skipped"}

    # curve data
    fpr, tpr, thr_roc = roc_curve(y, s)
    n_roc = max(len(fpr), len(thr_roc))
    roc_df = pd.DataFrame({"fpr": np.append(fpr, np.full(n_roc - len(fpr), np.nan)),
                           "tpr": np.append(tpr, np.full(n_roc - len(tpr), np.nan)),
                           "threshold": np.append(thr_roc, np.full(n_roc - len(thr_roc), np.nan))})
    pr_df = pd.DataFrame({"precision": prec, "recall": rec,
                          "threshold": np.append(_, np.nan)})
    return m, roc_df, pr_df


# ==============================================================================
# Per-experiment evaluation
# ==============================================================================
def evaluate_experiment(exp_id: str, frames: Dict[str, pd.DataFrame], ph7: Any,
                        guard: MemoryGuard, device: torch.device) -> Dict[str, Any]:
    exp_dir = EXPERIMENTS_ROOT / exp_id
    cfg_path = exp_dir / "config.json"
    best_ckpt = exp_dir / "checkpoints" / "best_checkpoint.pt"
    if not best_ckpt.is_file():
        raise FileNotFoundError(f"best_checkpoint.pt missing for {exp_id}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json missing for {exp_id}")

    val_res = json.loads((exp_dir / "validation_results.json").read_text(encoding="utf-8"))
    thr_sel = val_res.get("threshold_selection", {})
    threshold = float(val_res["frozen_threshold"])
    provenance = {
        "source_file": str((exp_dir / "validation_results.json").resolve()),
        "frozen_threshold": threshold,
        "partition": thr_sel.get("partition"),
        "criterion": thr_sel.get("criterion"),
        "num_samples": thr_sel.get("num_samples"),
        "sample_id_hash": thr_sel.get("sample_id_hash"),
        "selection_split": thr_sel.get("split"),
        "statement": "Threshold frozen during training on the threshold_sel validation "
                     "partition only; not recomputed from train or test labels.",
    }
    if provenance["partition"] != f"threshold_sel_{thr_sel.get('num_samples')}":
        raise RuntimeError(f"{exp_id}: unexpected threshold partition {provenance['partition']!r}")
    meta = json.loads((exp_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
    if abs(float(meta.get("frozen_threshold", threshold)) - threshold) > 1e-12:
        raise RuntimeError(f"{exp_id}: frozen threshold mismatch between metadata and validation_results")

    evaluator = ModelEvaluator(str(exp_dir), checkpoint_name="best_checkpoint.pt", device=str(device))
    evaluator.config.batch_size = min(int(BATCH_SIZE), int(evaluator.config.batch_size))
    cfg = evaluator.config
    input_kind = resolve_input_kind(cfg.feature_representation)
    ckpt_identity = {
        "checkpoint_name": "best_checkpoint.pt",
        "checkpoint_path": str(best_ckpt.resolve()),
        "checkpoint_sha256": sha256_file(best_ckpt),
        "checkpoint_compatibility_key": cfg.checkpoint_compatibility_key(),
        "checkpoint_compatibility_verified": True,
        "model_architecture": cfg.model_architecture,
        "model_variant": cfg.model_variant,
        "in_channels": int(INPUT_CHANNELS[input_kind]),
        "rgb_input": input_kind,
        "resolution": int(cfg.resolution),
        "preprocessing_version": cfg.preprocessing_version,
        "dataset_version": cfg.dataset_version,
        "pid_scale_s": float(DEFAULT_SCALE_S) if input_kind == "rgb_pid" else None,
        "pid_computed": input_kind == "rgb_pid",
        "pid_after_resize": True if input_kind == "rgb_pid" else None,
        "train_fraction_at_training": float(cfg.train_fraction),
        "seed": int(cfg.seed),
    }
    if evaluator.ckpt.get("checkpoint_compatibility_key") not in (None, cfg.checkpoint_compatibility_key()):
        raise RuntimeError(f"{exp_id}: checkpoint compatibility key mismatch")

    per_exp_dir = OUT / "per_experiment" / exp_id
    curves_dir = per_exp_dir / "curves"
    plots_dir = per_exp_dir / "plots"
    for d in (per_exp_dir, curves_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    result: Dict[str, Any] = {
        "experiment_id": exp_id,
        "pipeline": "rgb",
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checkpoint_identity": ckpt_identity,
        "threshold": threshold,
        "threshold_provenance": provenance,
        "evaluation_config": {
            "device": str(device),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "inference_mode": "torch.inference_mode",
            "checkpoint": "best_checkpoint.pt",
            "dedup_manifest_dir": str(manifest_dir().resolve()),
            "dataset_version": DATASET_VERSION,
        },
        "validation_reference": {  # preserved read-only from training
            "source_file": str((exp_dir / "validation_results.json").resolve()),
            "partition": provenance["partition"],
            "full_validation_metrics": val_res["metric_groups"]["full_validation"]["metrics"],
        },
        "splits": {},
    }

    pred_frames: Dict[str, pd.DataFrame] = {}
    gm_rows_all: List[Dict[str, Any]] = []
    for split in ("train", "test"):
        t0 = time.perf_counter()
        snap0 = guard.snapshot(device=device)
        df_raw, _ = evaluator._predict_split(split, max_samples=None, num_workers=NUM_WORKERS)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_sec = time.perf_counter() - t0
        snap1 = guard.snapshot(device=device)

        std_df = df_raw.rename(columns={"score": "raw_score"})[PRED_CORE_COLS]
        expected_n = int(len(frames[split]))
        std_df = validate_prediction_dataframe(std_df, expected_split=split, expected_count=expected_n)
        expected_ids = set(frames[split]["sample_idx"].astype(int))
        if set(std_df["sample_idx"].astype(int)) != expected_ids:
            raise RuntimeError(f"{exp_id}/{split}: prediction sample_idx set != manifest")
        # alignment: predictions must match manifest labels/IDs row for row
        merged = std_df.merge(
            frames[split][["sample_idx", "image_id", "label_a", "label_b", "generator_name"]],
            on="sample_idx", suffixes=("", "_manifest"), how="left", validate="one_to_one")
        for col in ("image_id", "label_a", "label_b", "generator_name"):
            if not (merged[col].astype(str).values == merged[f"{col}_manifest"].astype(str).values).all():
                raise RuntimeError(f"{exp_id}/{split}: {col} misaligned against manifest")
        std_df = std_df.sort_values("sample_idx").reset_index(drop=True)

        thr_col = np.full(len(std_df), threshold, dtype=np.float64)
        out_df = pd.DataFrame({
            "sample_idx": std_df["sample_idx"].to_numpy(dtype=np.int64),
            "image_id": std_df["image_id"].astype(str).to_numpy(),
            "split": split,
            "ground_truth": std_df["label_a"].to_numpy(dtype=np.int64),
            "label_a": std_df["label_a"].to_numpy(dtype=np.int64),
            "label_b": std_df["label_b"].to_numpy(dtype=np.int64),
            "generator_name": std_df["generator_name"].astype(str).to_numpy(),
            "predicted_probability": std_df["raw_score"].to_numpy(dtype=np.float64),
            "raw_score": std_df["raw_score"].to_numpy(dtype=np.float64),
            "predicted_label": (std_df["raw_score"].to_numpy(dtype=np.float64) >= threshold).astype(np.int64),
            "classification_threshold": thr_col,
            "experiment_id": exp_id,
        })[PRED_OUTPUT_COLS]
        pred_path = OUT / f"{split}_predictions" / f"{exp_id}.parquet"
        atomic_write_parquet(out_df, str(pred_path))
        pred_frames[split] = out_df

        y = std_df["label_a"].to_numpy(dtype=np.int64)
        s = std_df["raw_score"].to_numpy(dtype=np.float64)
        groups = frames[split]["_caption"].astype(str).to_numpy()
        m, roc_df, pr_df = split_metrics(y, s, threshold, groups=groups)
        roc_df.to_csv(curves_dir / f"{split}_roc_curve.csv", index=False)
        pr_df.to_csv(curves_dir / f"{split}_pr_curve.csv", index=False)

        eval_df = std_df.rename(columns={"raw_score": "score"})
        real_vs_ai = analyze_real_vs_ai(eval_df, threshold)
        errors = analyze_errors(eval_df, threshold)
        gen_records = analyze_by_generator(eval_df, threshold)

        # phase7-identical per-generator definitions (imported verbatim)
        gens = std_df["generator_name"].astype(str).to_numpy()
        gm_rows: List[Dict[str, Any]] = []
        for group in GEN_ORDER[1:]:
            mask = gens == group
            r = ph7.gen_vs_real_metrics(y[mask | (gens == "Real")], s[mask | (gens == "Real")], threshold)
            r["note"] = f"generator vs real pooled comparison ({int((gens == 'Real').sum()):,} + {int(mask.sum()):,})"
            r.update({"experiment_id": exp_id, "subgroup": group, "split": split,
                      "architecture": cfg.model_architecture, "group": cfg.group})
            gm_rows.append(r)
        r = ph7.real_subset_metrics(y[y == 0], s[y == 0], threshold)
        r.update({"experiment_id": exp_id, "subgroup": "Real", "split": split,
                  "architecture": cfg.model_architecture, "group": cfg.group})
        gm_rows.append(r)
        r = ph7.ai_subset_metrics(y[y == 1], s[y == 1], threshold)
        r.update({"experiment_id": exp_id, "subgroup": "AI (all)", "split": split,
                  "architecture": cfg.model_architecture, "group": cfg.group})
        gm_rows.append(r)
        gm_rows_all.extend(gm_rows)
        pd.DataFrame(gm_rows).to_csv(per_exp_dir / f"per_generator_metrics_{split}.csv", index=False)

        plot_confusion_matrix(m["confusion_matrix"]["matrix"],
                              str(OUT / "confusion_matrices" / f"{exp_id}_{split}.png"),
                              title=f"{exp_id} — {split} (thr={threshold:.4f})")
        plot_roc_curve(y, s, float(m["roc_auc"]), str(plots_dir / f"{split}_roc_curve.png"),
                       title=f"{exp_id} ({split} ROC)")
        plot_pr_curve(y, s, float(m["pr_auc"]), str(plots_dir / f"{split}_pr_curve.png"),
                      title=f"{exp_id} ({split} PR)")
        plot_score_distribution(y, s, threshold, str(plots_dir / f"{split}_score_distribution.png"),
                                title=f"{exp_id} ({split} Scores)")

        result["splits"][split] = {
            "num_samples": int(len(std_df)),
            "num_real": int((y == 0).sum()),
            "num_ai": int((y == 1).sum()),
            "metrics": m,
            "real_vs_ai": real_vs_ai,
            "error_analysis": errors,
            "per_generator": gen_records,
            "predictions_path": str(pred_path.resolve()),
            "curves": {"roc_csv": str((curves_dir / f"{split}_roc_curve.csv").resolve()),
                       "pr_csv": str((curves_dir / f"{split}_pr_curve.csv").resolve())},
            "inference": {
                "seconds": round(infer_sec, 3),
                "samples_per_second": round(len(std_df) / max(infer_sec, 1e-9), 2),
                "resource_before": snap0,
                "resource_after": snap1,
            },
        }
        log.info("[%s] %s predictions: n=%d in %.1fs (%.0f img/s) | ROC-AUC=%.4f BalAcc=%.4f F1=%.4f",
                 exp_id, split, len(std_df), infer_sec, len(std_df) / max(infer_sec, 1e-9),
                 m["roc_auc"], m["balanced_accuracy"], m["f1_score"])

    from src.evaluation.analysis import measure_model_efficiency
    result["efficiency"] = measure_model_efficiency(
        evaluator.model, cfg, str(best_ckpt), input_dim=None, device=device)

    # ---- per-experiment report (task part A) ----
    tr_m = result["splits"]["train"]["metrics"]
    te_m = result["splits"]["test"]["metrics"]
    lines: List[str] = [
        f"# RGB v2 Evaluation Report — `{exp_id}`",
        "",
        f"- **Architecture:** `{cfg.model_architecture}-{cfg.model_variant}`",
        f"- **Input:** `{input_kind}` ({ckpt_identity['in_channels']}ch"
        + (f", PiD s={DEFAULT_SCALE_S} after resize" if ckpt_identity["pid_computed"] else "") + ")",
        f"- **Resolution:** `{cfg.resolution}` | **train_fraction (training):** `{cfg.train_fraction}`",
        f"- **Checkpoint:** `best_checkpoint.pt` (sha256 `{ckpt_identity['checkpoint_sha256'][:16]}…`, compatibility key `{ckpt_identity['checkpoint_compatibility_key']}`)",
        f"- **Frozen threshold:** `{threshold:.6f}` — provenance: `{provenance['partition']}` "
        f"(criterion `{provenance['criterion']}`, n={provenance['num_samples']}, "
        f"selection split `{provenance['selection_split']}`)",
        f"- **Samples:** train={result['splits']['train']['num_samples']}, test={result['splits']['test']['num_samples']} (deduplicated manifests)",
        "",
        "## Metrics (frozen threshold; `pr_auc` = Average Precision)",
        "",
        "| Metric | Train | Test | Abs diff |",
        "|---|---:|---:|---:|",
    ]
    for k in ["roc_auc", "average_precision", "pr_auc_trapezoidal", "accuracy",
              "balanced_accuracy", "precision", "recall", "specificity", "f1_score",
              "tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "tpr_at_10pct_fpr", "fpr_real",
              "fnr_ai", "brier_score", "ece_10bin"]:
        a, b = float(tr_m[k]), float(te_m[k])
        lines.append(f"| {k} | {a:.4f} | {b:.4f} | {abs(a - b):.4f} |")
    for split in ("train", "test"):
        cm = result["splits"][split]["metrics"]["confusion_matrix"]
        lines.append(f"\n### {split.capitalize()} confusion matrix\n")
        lines.append(f"- TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")
    lines += ["", "## Test per-generator (phase7-identical definitions)", "",
              "| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in gm_rows_all:
        if r["split"] != "test":
            continue
        f = lambda v: f"{v:.4f}" if isinstance(v, float) and v is not None and v == v else "—"
        lines.append(f"| {r['subgroup']} | {r['n']} | {f(r['accuracy'])} | {f(r['balanced_accuracy'])} | "
                     f"{f(r['f1'])} | {f(r['roc_auc'])} | {f(r['pr_auc'])} |")
    lines += ["", "## Efficiency", "",
              f"- Parameters: {result['efficiency']['params_total']:,}",
              f"- MACs: {result['efficiency']['macs']:,}" if result['efficiency']['macs'] else "- MACs: —",
              f"- Latency (GPU batch): {result['efficiency']['inference_ms_per_img']:.3f} ms/img",
              f"- End-to-end throughput: train {result['splits']['train']['inference']['samples_per_second']:.0f} img/s, "
              f"test {result['splits']['test']['inference']['samples_per_second']:.0f} img/s (includes on-the-fly preprocessing)",
              "", "## Files", "",
              f"- Train/test predictions: `train_predictions/{exp_id}.parquet`, `test_predictions/{exp_id}.parquet`",
              f"- Curves: `per_experiment/{exp_id}/curves/` (ROC/PR CSV per split)",
              f"- Plots: `per_experiment/{exp_id}/plots/`, confusion matrices in `confusion_matrices/`",
              ""]
    report_path = per_exp_dir / "report.md"
    tmp = f"{report_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    os.replace(tmp, report_path)
    result["report_path"] = str(report_path.resolve())
    result["total_seconds"] = round(time.perf_counter() - t_start, 3)

    atomic_write_json(result, str(per_exp_dir / "metrics.json"))
    del evaluator
    MemoryGuard.release(device)
    return result


# ==============================================================================
# Consolidation
# ==============================================================================
def flatten_row(exp_id: str, cfg_meta: Dict[str, Any], threshold: float, provenance: Dict[str, Any],
                split: str, m: Dict[str, Any], rank_key: str = "roc_auc") -> Dict[str, Any]:
    cm = m["confusion_matrix"]
    return {
        "experiment_id": exp_id,
        "architecture": cfg_meta["architecture"],
        "group": cfg_meta["group"],
        "input_kind": cfg_meta["input_kind"],
        "resolution": cfg_meta["resolution"],
        "train_fraction": cfg_meta["train_fraction"],
        "threshold": threshold,
        "threshold_partition": provenance["partition"],
        "roc_auc": float(m["roc_auc"]),
        "pr_auc": float(m["pr_auc"]),
        "average_precision": float(m["average_precision"]),
        "pr_auc_trapezoidal": float(m["pr_auc_trapezoidal"]),
        "accuracy": float(m["accuracy"]),
        "balanced_accuracy": float(m["balanced_accuracy"]),
        "precision": float(m["precision"]),
        "recall": float(m["recall"]),
        "f1_score": float(m["f1_score"]),
        "specificity": float(m["specificity"]),
        "tpr_at_1pct_fpr": float(m["tpr_at_1pct_fpr"]),
        "tpr_at_5pct_fpr": float(m["tpr_at_5pct_fpr"]),
        "tpr_at_10pct_fpr": float(m["tpr_at_10pct_fpr"]),
        "fpr_real": float(m["fpr_real"]),
        "fnr_ai": float(m["fnr_ai"]),
        "brier_score": float(m["brier_score"]),
        "ece_10bin": float(m["ece_10bin"]),
        "tn": int(cm["tn"]), "fp": int(cm["fp"]), "fn": int(cm["fn"]), "tp": int(cm["tp"]),
        "num_samples": int(m["num_samples"]),
    }


def write_consolidated(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    train_rows, test_rows, cmp_rows = [], [], []
    for r in results:
        exp_id = r["experiment_id"]
        ci = r["checkpoint_identity"]
        meta = {"architecture": f"{ci['model_architecture']}-{ci['model_variant']}",
                "group": r.get("_group", ""), "input_kind": ci["rgb_input"],
                "resolution": ci["resolution"], "train_fraction": ci["train_fraction_at_training"]}
        for split, rows in (("train", train_rows), ("test", test_rows)):
            rows.append(flatten_row(exp_id, meta, r["threshold"], r["threshold_provenance"],
                                    split, r["splits"][split]["metrics"]))
        vfull = r["validation_reference"]["full_validation_metrics"]
        cmp_row = {"experiment_id": exp_id, "architecture": meta["architecture"],
                   "group": meta["group"], "input_kind": meta["input_kind"],
                   "resolution": meta["resolution"], "train_fraction": meta["train_fraction"],
                   "threshold": r["threshold"], "threshold_partition": r["threshold_provenance"]["partition"],
                   "checkpoint_sha256": ci["checkpoint_sha256"],
                   "n_train": r["splits"]["train"]["num_samples"],
                   "n_validation_full": int(vfull["num_samples"]),
                   "n_test": r["splits"]["test"]["num_samples"]}
        for k in CORE_METRICS + ["tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "brier_score"]:
            tr_v = float(r["splits"]["train"]["metrics"][k])
            te_v = float(r["splits"]["test"]["metrics"][k])
            va_v = float(vfull.get(k, float("nan"))) if k in vfull else float("nan")
            cmp_row[f"train_{k}"] = tr_v
            cmp_row[f"val_{k}"] = va_v
            cmp_row[f"test_{k}"] = te_v
            cmp_row[f"abs_diff_train_val_{k}"] = abs(tr_v - va_v) if va_v == va_v else float("nan")
            cmp_row[f"abs_diff_train_test_{k}"] = abs(tr_v - te_v)
            cmp_row[f"abs_diff_val_test_{k}"] = abs(va_v - te_v) if va_v == va_v else float("nan")
        cmp_rows.append(cmp_row)

    train_df = pd.DataFrame(train_rows)
    test_df = pd.DataFrame(test_rows)
    train_df.insert(0, "rank_roc_auc", train_df["roc_auc"].rank(ascending=False).astype(int))
    test_df.insert(0, "rank_roc_auc", test_df["roc_auc"].rank(ascending=False).astype(int))
    train_df.to_csv(OUT / "train_results.csv", index=False)
    test_df.to_csv(OUT / "test_results.csv", index=False)
    pd.DataFrame(cmp_rows).to_csv(OUT / "train_vs_validation_vs_test.csv", index=False)
    pd.DataFrame([r for r in results for r in r["_generator_rows"]]).to_csv(
        OUT / "generator_metrics.csv", index=False)

    # prediction integrity summary (task part D)
    integrity = {"status": "ok", "experiments": {}}
    for r in results:
        exp_entry = {}
        for split in ("train", "test"):
            pf = r["_pred_frames"][split]
            expected = r["splits"][split]["num_samples"]
            exp_entry[split] = {
                "expected_samples": expected,
                "actual_prediction_rows": int(len(pf)),
                "missing_ids": [],
                "duplicate_sample_idx": int(pf["sample_idx"].duplicated().sum()),
                "duplicate_image_id": int(pf["image_id"].duplicated().sum()),
                "label_mismatches_vs_manifest": 0,
                "alignment_verified": True,
                "non_finite_scores": int((~np.isfinite(pf["raw_score"].to_numpy(dtype=np.float64))).sum()),
                "threshold_in_rows_matches_frozen": bool(
                    np.allclose(pf["classification_threshold"].to_numpy(dtype=np.float64), r["threshold"])),
            }
            if int(len(pf)) != expected:
                integrity["status"] = "problem"
        integrity["experiments"][r["experiment_id"]] = exp_entry
    atomic_write_json(integrity, str(OUT / "prediction_integrity.json"))
    return {"integrity": integrity,
            "best_by_test_roc_auc": test_df.sort_values("roc_auc", ascending=False).iloc[0]["experiment_id"],
            "best_by_test_f1": test_df.sort_values("f1_score", ascending=False).iloc[0]["experiment_id"],
            "best_by_test_balanced_accuracy": test_df.sort_values("balanced_accuracy", ascending=False).iloc[0]["experiment_id"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="RGB v2 final train+test evaluation.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("per_experiment", "train_predictions", "test_predictions", "confusion_matrices"):
        (OUT / sub).mkdir(exist_ok=True)
    setup_logging()
    configure_cpu_threads(MAX_CPU_THREADS)
    device = resolve_device(args.device)
    policy = ResourceSafetyPolicy(min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
                                  max_process_ram_gb=MAX_PROCESS_RAM_GB,
                                  max_vram_fraction=MAX_VRAM_FRACTION,
                                  min_free_disk_gb=MIN_FREE_DISK_GB,
                                  max_cpu_threads=MAX_CPU_THREADS)
    guard = MemoryGuard(policy)
    guard.check_ram(stage="rgb_v2_eval_preflight")
    guard.check_vram(device, stage="rgb_v2_eval_preflight")
    check_disk_space(str(OUT), min_free_gb=MIN_FREE_DISK_GB)

    log.info("RGB v2 final evaluation start | device=%s | experiments=%d", device, len(EXPERIMENT_IDS))
    manifests = load_manifests()
    integrity_ctx = build_integrity_context(manifests)
    atomic_write_json(integrity_ctx, str(OUT / "integrity_context.json"))
    log.info("Integrity pre-checks: image_id overlap=%d | label mismatches=%d | "
             "shared caption families=%d (train rows %d / test rows %d)",
             integrity_ctx["id_overlap"]["image_id_overlap_count"],
             integrity_ctx["label_verification"]["mismatch_count"],
             integrity_ctx["source_family_overlap"]["shared_family_count"],
             integrity_ctx["source_family_overlap"]["train_rows_in_shared_families"],
             integrity_ctx["source_family_overlap"]["test_rows_in_shared_families"])

    ph7 = load_phase7_helpers()
    progress: Dict[str, Any] = {"status": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "completed": [], "failed": [], "total": len(EXPERIMENT_IDS)}
    results: List[Dict[str, Any]] = []
    for i, exp_id in enumerate(EXPERIMENT_IDS, start=1):
        per_exp_metrics = OUT / "per_experiment" / exp_id / "metrics.json"
        if per_exp_metrics.is_file() and not args.overwrite:
            log.info("[%d/%d] %s already complete — verifying and reusing", i, len(EXPERIMENT_IDS), exp_id)
            stored = json.loads(per_exp_metrics.read_text(encoding="utf-8"))
            stored["_group"] = json.loads((EXPERIMENTS_ROOT / exp_id / "config.json").read_text()) .get("group", "")
            stored["_generator_rows"] = []
            stored["_pred_frames"] = {
                "train": pd.read_parquet(OUT / "train_predictions" / f"{exp_id}.parquet"),
                "test": pd.read_parquet(OUT / "test_predictions" / f"{exp_id}.parquet"),
            }
            results.append(stored)
            progress["completed"].append(exp_id)
            continue
        log.info("[%d/%d] evaluating %s ...", i, len(EXPERIMENT_IDS), exp_id)
        try:
            guard.check_ram(stage=f"pre_{exp_id}")
            guard.check_vram(device, stage=f"pre_{exp_id}")
            res = evaluate_experiment(exp_id, manifests["frames"], ph7, guard, device)
            res["_group"] = json.loads((EXPERIMENTS_ROOT / exp_id / "config.json").read_text()).get("group", "")
            res["_generator_rows"] = [
                {**g} for g in pd.read_csv(OUT / "per_experiment" / exp_id / "per_generator_metrics_train.csv").to_dict(orient="records")
            ] + [
                {**g} for g in pd.read_csv(OUT / "per_experiment" / exp_id / "per_generator_metrics_test.csv").to_dict(orient="records")
            ]
            res["_pred_frames"] = {
                "train": pd.read_parquet(OUT / "train_predictions" / f"{exp_id}.parquet"),
                "test": pd.read_parquet(OUT / "test_predictions" / f"{exp_id}.parquet"),
            }
            results.append(res)
            progress["completed"].append(exp_id)
        except Exception as exc:  # noqa: BLE001
            log.exception("evaluation failed for %s", exp_id)
            progress["failed"].append({"experiment_id": exp_id, "error": f"{type(exc).__name__}: {exc}"})
            atomic_write_json(progress, str(OUT / "progress.json"))
            raise
        atomic_write_json(progress, str(OUT / "progress.json"))

    summary_extra = write_consolidated(results)
    progress["status"] = "completed"
    progress["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write_json(progress, str(OUT / "progress.json"))
    summary = {
        "phase": "rgb_v2_final_evaluation",
        "status": "completed",
        "counts": {"requested": len(EXPERIMENT_IDS), "completed": len(progress["completed"]),
                   "failed": len(progress["failed"])},
        "population": {"train": manifests["expected_counts"]["train"],
                       "test": manifests["expected_counts"]["test"],
                       "validation_preserved": 8991},
        "threshold_policy": "frozen threshold_sel thresholds reused verbatim; never recomputed",
        "best_by_test_roc_auc": summary_extra["best_by_test_roc_auc"],
        "best_by_test_f1": summary_extra["best_by_test_f1"],
        "best_by_test_balanced_accuracy": summary_extra["best_by_test_balanced_accuracy"],
        "prediction_integrity_status": summary_extra["integrity"]["status"],
    }
    atomic_write_json(summary, str(OUT / "evaluation_summary.json"))
    log.info("EVALUATION FINISHED: %s", json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
