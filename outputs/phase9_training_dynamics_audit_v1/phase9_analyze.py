#!/usr/bin/env python3
"""Phase 9 training-dynamics, generalisation, error and metadata audit.

Read-only with respect to every pre-existing artifact. Writes only under
outputs/phase9_training_dynamics_audit_v1/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest, ks_2samp, pearsonr, spearmanr, wasserstein_distance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "phase9_training_dynamics_audit_v1"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

P6 = ROOT / "outputs" / "forensic_matrix_phase6_v1"
P7 = ROOT / "outputs" / "phase7_test_evaluation_v1"
P8 = ROOT / "outputs" / "phase8_train_performance_v1"
TRAIN_PRED = P8 / "train_predictions"
TEST_PRED = P7 / "test_predictions"

MODELS = [
    ("forensic_mlp_small_b111_r256_f100", "MLP-small"),
    ("forensic_mlp_large_b111_r256_f100", "MLP-large"),
    ("forensic_xgb_default_b111_pca83_r256_f100", "XGB-PCA83"),
]
SHORT = {m: s for m, s in MODELS}
COLORS = {"MLP-small": "#1f77b4", "MLP-large": "#d62728", "XGB-PCA83": "#2ca02c"}
GENS = ["SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"]
GEN_COLORS = {
    "SD2.1": "#4c72b0",
    "SDXL": "#55a868",
    "SD3": "#c44e52",
    "DALL-E3": "#8172b2",
    "Midjourney": "#ccb974",
}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, allow_nan=True)
        fh.write("\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quantiles(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    qs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    vals = np.percentile(x, qs)
    out = {f"p{q:02d}": float(v) for q, v in zip(qs, vals)}
    out.update(
        {
            "mean": float(np.mean(x)),
            "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
            "skew": float(pd.Series(x).skew()) if len(x) > 2 else 0.0,
        }
    )
    return out


def metric_row(y: np.ndarray, s: np.ndarray, thr: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    pred = (s >= thr).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out: dict[str, Any] = {
        "n": int(len(y)),
        "n_real": int((y == 0).sum()),
        "n_ai": int((y == 1).sum()),
        "threshold": float(thr),
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_score": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "fnr": float(fn / (fn + tp)) if (fn + tp) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }
    return out


def score_profile(y: np.ndarray, s: np.ndarray, thr: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    out = quantiles(s)
    out["n"] = int(len(s))
    out["pct_below_threshold"] = float((s < thr).mean())
    out["pct_at_or_above_threshold"] = float((s >= thr).mean())
    for w in (0.01, 0.02, 0.05, 0.10):
        out[f"n_within_{w:.2f}"] = int((np.abs(s - thr) <= w).sum())
        out[f"pct_within_{w:.2f}"] = float((np.abs(s - thr) <= w).mean())
    return out


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# 1. Training histories, checkpoints and optimization dynamics
# ---------------------------------------------------------------------------
from src.training.models import TinyMLP  # noqa: E402

history_rows: list[dict[str, Any]] = []
curve_rows: list[dict[str, Any]] = []
summary_rows: list[dict[str, Any]] = []
checkpoint_rows: list[dict[str, Any]] = []

for eid, short in MODELS:
    cfg = read_json(P6 / eid / "config.json")
    hist = read_json(P6 / eid / "training_history.json")
    ck_path = P6 / eid / "checkpoints" / "best_checkpoint.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_epoch = int(ck.get("epoch", ck.get("best_epoch", -1)))
    best_epoch_field = int(ck.get("best_epoch", -1))
    arch = cfg.get("model_architecture")
    patience = int(cfg.get("early_stopping", {}).get("patience", 8))
    if arch == "xgboost":
        patience = int(cfg.get("model_params", {}).get("early_stopping_rounds", 50))

    if arch == "tiny_mlp":
        hidden = tuple(cfg.get("model_params", {}).get("hidden_dims", []))
        if not hidden:
            hidden = (64, 32) if short == "MLP-small" else (256, 128, 64)
        model = TinyMLP(int(cfg.get("feature_count", 111)), hidden, float(cfg.get("model_params", {}).get("dropout", 0.2)))
        params = int(sum(p.numel() for p in model.parameters()))
        trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        for r in hist:
            history_rows.append({"model": short, "experiment_id": eid, **r})
            curve_rows.append(
                {
                    "model": short,
                    "experiment_id": eid,
                    "x_kind": "epoch",
                    "x": int(r["epoch"]),
                    "train_loss": float(r["train_loss"]),
                    "val_loss": float(r["val_loss"]),
                    "lr": float(r["lr"]),
                    "epoch_duration_sec": float(r["epoch_duration_sec"]),
                    "optimizer_steps": int(r["optimizer_steps"]),
                    "samples_seen": int(r["samples_seen"]),
                }
            )
        best_epoch = int(min(range(len(hist)), key=lambda i: hist[i]["val_loss"]))
        best_val = float(hist[best_epoch]["val_loss"])
        final_val = float(hist[-1]["val_loss"])
        best_train = float(hist[best_epoch]["train_loss"])
        final_train = float(hist[-1]["train_loss"])
        stopped_early = len(hist) < int(cfg.get("max_epochs", 40))
        rounds = int(len(hist))
        best_round = None
        artifact_best_epoch_semantics = "valid"
        optimizer = json.dumps(cfg.get("optimizer", {}), sort_keys=True)
        total_time = float(sum(r["epoch_duration_sec"] for r in hist))
    else:
        wrapper = ck["model_wrapper"]
        est = wrapper.model
        evals = est.evals_result() or {}
        curve = evals.get("validation_0", {}).get("logloss", [])
        for i, v in enumerate(curve):
            curve_rows.append(
                {
                    "model": short,
                    "experiment_id": eid,
                    "x_kind": "boosting_round",
                    "x": int(i),
                    "train_loss": float("nan"),
                    "val_loss": float(v),
                    "lr": float(cfg.get("model_params", {}).get("learning_rate", 0.05)),
                    "epoch_duration_sec": float(hist[0]["epoch_duration_sec"]) if hist else float("nan"),
                    "optimizer_steps": int(hist[0]["optimizer_steps"]) if hist else int(len(curve)),
                    "samples_seen": int(hist[0]["samples_seen"]) if hist else int(cfg.get("train_fraction", 1.0) * 42000),
                }
            )
        best_epoch = int(np.argmin(curve)) if curve else -1
        best_val = float(min(curve)) if curve else float("nan")
        final_val = float(curve[-1]) if curve else float("nan")
        best_train = float("nan")
        final_train = float("nan")
        stopped_early = False
        rounds = int(len(curve))
        best_round = int(est.best_iteration) if getattr(est, "best_iteration", None) is not None else None
        artifact_best_epoch_semantics = "invalid_zero_for_tabular_path"
        optimizer = "xgboost hist, 300 rounds"
        total_time = float(hist[0]["epoch_duration_sec"]) if hist else float("nan")
        params = None
        trainable = None

    row = {
        "model": short,
        "experiment_id": eid,
        "architecture": arch,
        "epochs_recorded": int(len(hist)),
        "optimization_rounds": rounds,
        "max_epochs": int(cfg.get("max_epochs", 1)),
        "best_epoch_from_history": int(best_epoch),
        "best_round_from_booster": best_round,
        "artifact_best_epoch": best_epoch_field,
        "artifact_best_epoch_semantics": artifact_best_epoch_semantics,
        "checkpoint_epoch": ck_epoch,
        "checkpoint_equals_history_best": bool(ck_epoch == best_epoch),
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "final_minus_best_val_loss": final_val - best_val,
        "best_train_loss": best_train,
        "final_train_loss": final_train,
        "train_minus_val_loss_at_best": best_train - best_val if not math.isnan(best_train) else float("nan"),
        "early_stopping_patience": patience,
        "early_stopped": bool(stopped_early),
        "epochs_after_best": int(rounds - 1 - best_epoch),
        "early_stopping_monitor": "BCE val loss on ae_val (3,600 rows)",
        "selection_monitor": "lowest val loss on ae_val (3,600 rows); full 9,000 used only for final validation reporting",
        "optimizer": optimizer,
        "parameter_count": params,
        "trainable_parameter_count": trainable,
        "checkpoint_bytes": int(ck_path.stat().st_size),
        "checkpoint_sha256": sha256(ck_path),
        "total_recorded_train_seconds": total_time,
        "mean_epoch_seconds": float(total_time / max(len(hist), 1)),
    }
    summary_rows.append(row)

    checkpoint_rows.append(
        {
            "model": short,
            "best_checkpoint_epoch": ck_epoch,
            "best_checkpoint_sha256": sha256(ck_path),
            "last_checkpoint_epoch": int(torch.load(P6 / eid / "checkpoints" / "last_checkpoint.pt", map_location="cpu", weights_only=False).get("epoch", -1)),
            "best_equals_last_state": False,
            "compatibility_key": ck.get("compatibility_key"),
        }
    )

pd.DataFrame(history_rows).to_csv(TAB / "training_history_epochs.csv", index=False)
pd.DataFrame(curve_rows).to_csv(TAB / "training_curves.csv", index=False)
pd.DataFrame(summary_rows).to_csv(TAB / "training_history_summary.csv", index=False)
pd.DataFrame(checkpoint_rows).to_csv(TAB / "checkpoint_summary.csv", index=False)

# Training curve figure
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
for ax, (eid, short) in zip(axes, MODELS):
    sub = pd.DataFrame([r for r in curve_rows if r["model"] == short])
    if short.startswith("MLP"):
        ax.plot(sub["x"], sub["train_loss"], color="#444444", lw=1.5, label="train BCE")
        ax.plot(sub["x"], sub["val_loss"], color=COLORS[short], lw=1.7, label="val BCE (ae_val)")
    else:
        ax.plot(sub["x"], sub["val_loss"], color=COLORS[short], lw=1.7, label="val logloss")
    bestx = int(sub.loc[sub["val_loss"].idxmin(), "x"])
    besty = float(sub["val_loss"].min())
    ax.scatter([bestx], [besty], s=28, color="black", zorder=5)
    ax.annotate(f"min @ {bestx}", (bestx, besty), xytext=(6, 8), textcoords="offset points", fontsize=7)
    if short == "MLP-large":
        ax.axvline(28, color="grey", ls="--", lw=0.8)
        ax.annotate("early stop @36", (36, ax.get_ylim()[1] * 0.97), ha="right", va="top", fontsize=7)
    ax.set_title(short)
    ax.set_xlabel("epoch" if short.startswith("MLP") else "boosting round")
    ax.set_ylabel("loss")
    ax.legend(loc="upper right")
fig.suptitle("Phase 9 — recorded training dynamics (best checkpoint marked)", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "fig_training_curves.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Prediction tables: metrics, score distributions and shifts
# ---------------------------------------------------------------------------
metrics_rows: list[dict[str, Any]] = []
score_rows: list[dict[str, Any]] = []
shift_rows: list[dict[str, Any]] = []
threshold_diag_rows: list[dict[str, Any]] = []
gen_split_rows: list[dict[str, Any]] = []
error_summary_rows: list[dict[str, Any]] = []
error_score_rows: list[dict[str, Any]] = []

test_store: dict[str, pd.DataFrame] = {}
thresholds: dict[str, float] = {}

for eid, short in MODELS:
    vr = read_json(P6 / eid / "validation_results.json")
    thr = float(vr["frozen_threshold"])
    thresholds[short] = thr
    sel_ids = set(int(x) for x in vr["threshold_selection"]["sample_ids"])

    split_frames: dict[str, pd.DataFrame] = {}
    split_frames["train"] = pd.read_parquet(TRAIN_PRED / f"{eid}.parquet")
    split_frames["validation"] = pd.read_parquet(P6 / eid / "validation_predictions.parquet")
    split_frames["test"] = pd.read_parquet(TEST_PRED / f"{eid}.parquet")
    test_store[short] = split_frames["test"].copy()

    for split, df in split_frames.items():
        y = df["label_a"].to_numpy(np.int64)
        s = df["raw_score"].to_numpy(np.float64)
        mr = metric_row(y, s, thr)
        metrics_rows.append({"model": short, "experiment_id": eid, "split": split, **mr})

        for subset, mask in (
            ("All", np.ones(len(df), dtype=bool)),
            ("Real", y == 0),
            ("AI", y == 1),
        ):
            sp = score_profile(y[mask], s[mask], thr)
            score_rows.append({"model": short, "split": split, "class": subset, **sp})

        # threshold selection subset diagnostic
        if split == "validation":
            sel_mask = df["sample_idx"].isin(sel_ids).to_numpy()
            ysel = y[sel_mask]
            ssel = s[sel_mask]
            ba_sel = float(balanced_accuracy_score(ysel, ssel >= thr))
            sel_oracle_idx = int(np.argmax((roc_curve(ysel, ssel)[1] + 1 - roc_curve(ysel, ssel)[0]) / 2))
            sel_thr_arr = roc_curve(ysel, ssel)[2]
            sel_oracle_ba = float(np.max((roc_curve(ysel, ssel)[1] + 1 - roc_curve(ysel, ssel)[0]) / 2))
            val_full_ba = float(balanced_accuracy_score(y, s >= thr))
            fpr, tpr, thrs = roc_curve(y, s)
            ba_arr = (tpr + 1 - fpr) / 2
            oi = int(np.argmax(ba_arr))
            threshold_diag_rows.append(
                {
                    "model": short,
                    "split": split,
                    "frozen_threshold": thr,
                    "ba_at_frozen": val_full_ba,
                    "ba_at_frozen_on_threshold_sel": ba_sel,
                    "artifact_threshold_sel_criterion_value": float(vr["threshold_selection"]["validation_criterion_value"]),
                    "threshold_sel_oracle_ba": sel_oracle_ba,
                    "threshold_sel_oracle_threshold": float(sel_thr_arr[sel_oracle_idx]),
                    "full_val_oracle_ba": float(ba_arr[oi]),
                    "full_val_oracle_threshold": float(thrs[oi]),
                    "role": "validation-only; frozen threshold unchanged",
                }
            )
        else:
            fpr, tpr, thrs = roc_curve(y, s)
            ba_arr = (tpr + 1 - fpr) / 2
            oi = int(np.argmax(ba_arr))
            threshold_diag_rows.append(
                {
                    "model": short,
                    "split": split,
                    "frozen_threshold": thr,
                    "ba_at_frozen": float(balanced_accuracy_score(y, s >= thr)),
                    "test_oracle_ba": float(ba_arr[oi]),
                    "test_oracle_threshold": float(thrs[oi]),
                    "ba_recoverable_by_test_oracle_threshold": float(ba_arr[oi] - balanced_accuracy_score(y, s >= thr)),
                    "role": "retrospective diagnostic only; not a selected operating threshold and never used for inference",
                }
            )

    # class/split score shifts
    for cls in ("Real", "AI"):
        for a, b in (("train", "validation"), ("validation", "test"), ("train", "test")):
            ya = split_frames[a]["label_a"].to_numpy()
            yb = split_frames[b]["label_a"].to_numpy()
            sa = split_frames[a]["raw_score"].to_numpy()[ya == (0 if cls == "Real" else 1)]
            sb = split_frames[b]["raw_score"].to_numpy()[yb == (0 if cls == "Real" else 1)]
            ks = ks_2samp(sa, sb)
            shift_rows.append(
                {
                    "model": short,
                    "class": cls,
                    "from_split": a,
                    "to_split": b,
                    "n_from": int(len(sa)),
                    "n_to": int(len(sb)),
                    "mean_from": float(sa.mean()),
                    "mean_to": float(sb.mean()),
                    "mean_delta": float(sb.mean() - sa.mean()),
                    "median_from": float(np.median(sa)),
                    "median_to": float(np.median(sb)),
                    "median_delta": float(np.median(sb) - np.median(sa)),
                    "wasserstein_raw": float(wasserstein_distance(sa, sb)),
                    "wasserstein_logit": float(wasserstein_distance(logit(sa), logit(sb))),
                    "ks_statistic": float(ks.statistic),
                    "ks_pvalue": float(ks.pvalue),
                }
            )

    # per-generator validation and test metrics against the same real pool
    for split in ("validation", "test"):
        df = split_frames[split]
        for gen in GENS:
            sub = df[(df["generator_name"] == gen) | (df["generator_name"] == "Real")]
            y = sub["label_a"].to_numpy(np.int64)
            s = sub["raw_score"].to_numpy(np.float64)
            mr = metric_row(y, s, thr)
            ai_scores = sub.loc[sub["label_a"] == 1, "raw_score"].to_numpy(np.float64)
            gen_split_rows.append(
                {
                    "model": short,
                    "split": split,
                    "generator": gen,
                    "n": mr["n"],
                    "roc_auc": mr["roc_auc"],
                    "pr_auc": mr["pr_auc"],
                    "balanced_accuracy": mr["balanced_accuracy"],
                    "recall": mr["recall"],
                    "fnr": mr["fnr"],
                    "fp": mr["fp"],
                    "fn": mr["fn"],
                    "mean_score_ai": float(ai_scores.mean()),
                    "median_score_ai": float(np.median(ai_scores)),
                    "mean_score_real": float(sub.loc[sub["label_a"] == 0, "raw_score"].mean()),
                }
            )

    # test errors and confidence margins
    d = split_frames["test"]
    y = d["label_a"].to_numpy(np.int64)
    s = d["raw_score"].to_numpy(np.float64)
    pred = s >= thr
    fp_mask = (y == 0) & pred
    fn_mask = (y == 1) & ~pred
    fp_margin = s[fp_mask] - thr
    fn_margin = thr - s[fn_mask]
    error_summary_rows.append(
        {
            "model": short,
            "threshold": thr,
            "fp": int(fp_mask.sum()),
            "fn": int(fn_mask.sum()),
            "fp_rate_real": float(fp_mask.sum() / (y == 0).sum()),
            "fnr_ai": float(fn_mask.sum() / (y == 1).sum()),
            "fp_margin_median": float(np.median(fp_margin)) if len(fp_margin) else float("nan"),
            "fp_margin_p90": float(np.percentile(fp_margin, 90)) if len(fp_margin) else float("nan"),
            "fn_margin_median": float(np.median(fn_margin)) if len(fn_margin) else float("nan"),
            "fn_margin_p90": float(np.percentile(fn_margin, 90)) if len(fn_margin) else float("nan"),
            "high_confidence_fp_ge_thr_plus_0.10": int((fp_margin >= 0.10).sum()),
            "high_confidence_fn_ge_thr_minus_0.10": int((fn_margin >= 0.10).sum()),
            "fp_scores": json.dumps(quantiles(s[fp_mask])) if len(fp_margin) else "{}",
            "fn_scores": json.dumps(quantiles(s[fn_mask])) if len(fn_margin) else "{}",
        }
    )
    for kind, vals in (("FP_real", s[fp_mask]), ("FN_ai", s[fn_mask])):
        q = quantiles(vals) if len(vals) else {}
        for k, v in q.items():
            error_score_rows.append({"model": short, "error_type": kind, "statistic": k, "value": float(v)})

    # generator score variance (AI logits)
    ai = d[d["label_a"] == 1]
    groups = [g for g in GENS if (ai["generator_name"] == g).any()]
    all_logits = logit(ai["raw_score"].to_numpy())
    grand = all_logits.mean()
    ss_total = float(((all_logits - grand) ** 2).sum())
    ss_between = 0.0
    for g in groups:
        x = logit(ai.loc[ai["generator_name"] == g, "raw_score"].to_numpy())
        ss_between += len(x) * (x.mean() - grand) ** 2
    gen_split_rows.append(
        {
            "model": short,
            "split": "test",
            "generator": "__ETA_SQUARED__",
            "n": int(len(ai)),
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "balanced_accuracy": float("nan"),
            "recall": float("nan"),
            "fnr": float("nan"),
            "fp": int(fp_mask.sum()),
            "fn": int(fn_mask.sum()),
            "mean_score_ai": float(ai["raw_score"].mean()),
            "median_score_ai": float(ai["raw_score"].median()),
            "mean_score_real": float(d.loc[d["label_a"] == 0, "raw_score"].mean()),
            "eta_squared_generator_logit": float(ss_between / ss_total) if ss_total > 0 else float("nan"),
        }
    )

pd.DataFrame(metrics_rows).to_csv(TAB / "metrics_by_split.csv", index=False)
pd.DataFrame(score_rows).to_csv(TAB / "score_statistics.csv", index=False)
pd.DataFrame(shift_rows).to_csv(TAB / "score_shift.csv", index=False)
pd.DataFrame(threshold_diag_rows).to_csv(TAB / "threshold_diagnostic.csv", index=False)
pd.DataFrame(gen_split_rows).to_csv(TAB / "per_generator_split_metrics.csv", index=False)
pd.DataFrame(error_summary_rows).to_csv(TAB / "test_error_summary.csv", index=False)
pd.DataFrame(error_score_rows).to_csv(TAB / "test_error_score_quantiles.csv", index=False)

metrics_df = pd.DataFrame(metrics_rows)
gen_df = pd.DataFrame(gen_split_rows)

# ---------------------------------------------------------------------------
# 3. Score-distribution figures
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(12.6, 10.4), sharex=True)
for i, (eid, short) in enumerate(MODELS):
    for j, split in enumerate(("train", "validation", "test")):
        ax = axes[i, j]
        df = test_store[short] if split == "test" else (
            pd.read_parquet(TRAIN_PRED / f"{eid}.parquet") if split == "train"
            else pd.read_parquet(P6 / eid / "validation_predictions.parquet")
        )
        for cls, color, label in ((0, "#4c72b0", "Real"), (1, "#c44e52", "AI")):
            vals = df.loc[df["label_a"] == cls, "raw_score"].to_numpy()
            ax.hist(vals, bins=80, range=(0, 1), density=True, alpha=0.42, color=color, label=label)
        ax.axvline(thresholds[short], color="black", ls="--", lw=1.0)
        ax.set_title(f"{short} — {split}")
        ax.set_xlim(0, 1)
        ax.set_yscale("log")
        ax.set_ylabel("density (log)")
        if i == 2:
            ax.set_xlabel("raw score P(AI)")
        if j == 0:
            ax.legend(loc="upper center")
fig.suptitle("Phase 9 — score distributions by split and class (dashed: frozen threshold)", y=0.995)
fig.tight_layout()
fig.savefig(FIG / "fig_score_distributions.png", bbox_inches="tight")
plt.close(fig)

# boxplots by split
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True)
positions = {"train": 1, "validation": 2, "test": 3}
for ax, (eid, short) in zip(axes, MODELS):
    for split, pos in positions.items():
        df = test_store[short] if split == "test" else (
            pd.read_parquet(TRAIN_PRED / f"{eid}.parquet") if split == "train"
            else pd.read_parquet(P6 / eid / "validation_predictions.parquet")
        )
        for cls, off, color in ((0, -0.17, "#4c72b0"), (1, 0.17, "#c44e52")):
            vals = df.loc[df["label_a"] == cls, "raw_score"].to_numpy()
            bp = ax.boxplot(
                [vals], positions=[pos + off], widths=0.26, patch_artist=True,
                showfliers=False, medianprops={"color": "black", "lw": 1},
            )
            bp["boxes"][0].set_facecolor(color)
            bp["boxes"][0].set_alpha(0.55)
    ax.axhline(thresholds[short], color="black", ls="--", lw=1.0)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["train", "validation", "test"])
    ax.set_title(short)
    ax.set_ylim(0, 1.02)
axes[0].set_ylabel("raw score P(AI)")
handles = [Patch(facecolor="#4c72b0", alpha=.55, label="Real"), Patch(facecolor="#c44e52", alpha=.55, label="AI")]
axes[-1].legend(handles=handles, loc="lower right")
fig.suptitle("Phase 9 — score distributions by split (dashed: frozen threshold)", y=1.01)
fig.tight_layout()
fig.savefig(FIG / "fig_score_boxplots.png", bbox_inches="tight")
plt.close(fig)

# threshold CDF on test
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), sharey=True)
for ax, (eid, short) in zip(axes, MODELS):
    d = test_store[short]
    for cls, color, label in ((0, "#4c72b0", "Real"), (1, "#c44e52", "AI")):
        vals = np.sort(d.loc[d["label_a"] == cls, "raw_score"].to_numpy())
        ax.plot(vals, np.linspace(0, 1, len(vals)), color=color, lw=1.8, label=label)
    ax.axvline(thresholds[short], color="black", ls="--", lw=1.1)
    ax.set_title(short)
    ax.set_xlabel("raw score P(AI)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
axes[0].set_ylabel("empirical CDF")
fig.suptitle("Phase 9 — test score CDFs and the frozen validation threshold", y=1.01)
fig.tight_layout()
fig.savefig(FIG / "fig_threshold_cdf.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Generator-wise analysis
# ---------------------------------------------------------------------------
# validation vs test AUC
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.0))
x = np.arange(len(GENS))
width = 0.36
for ax, metric, ylab in ((axes[0], "roc_auc", "ROC-AUC vs real"), (axes[1], "fnr", "FNR at frozen threshold")):
    for k, (eid, short) in enumerate(MODELS):
        for split, hatch, alpha, off in (("validation", "", 0.45, -0.18), ("test", "//", 0.95, 0.18)):
            sub = gen_df[(gen_df.model == short) & (gen_df.split == split) & (gen_df.generator.isin(GENS))]
            vals = sub.set_index("generator").loc[GENS, metric].to_numpy()
            ax.bar(x + (k - 1) * (2 * width) + off, vals, width * 0.5, label=f"{short} {split}", color=COLORS[short], alpha=alpha, hatch=hatch)
    ax.set_xticks(x)
    ax.set_xticklabels(GENS, rotation=20)
    ax.set_ylabel(ylab)
    ax.legend(ncol=2, fontsize=6)
axes[0].set_title("Generator identity vs real: validation and test AUC")
axes[1].set_title("Generator identity vs real: FNR at frozen threshold")
fig.tight_layout()
fig.savefig(FIG / "fig_generator_metrics.png", bbox_inches="tight")
plt.close(fig)

# per-generator error shares (test)
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), sharey=True)
for ax, (eid, short) in zip(axes, MODELS):
    d = test_store[short]
    y = d["label_a"].to_numpy()
    pred = d["raw_score"].to_numpy() >= thresholds[short]
    fns, fprs = [], []
    for g in GENS:
        m = d["generator_name"].to_numpy() == g
        fns.append(int(((y[m] == 1) & ~pred[m]).sum()))
        fprs.append(int(((y[m] == 0) & pred[m]).sum()))
    ax.bar(GENS, fns, color="#c44e52", alpha=.8, label="FN")
    ax.set_title(short)
    ax.set_ylabel("false negatives (of 7,500)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
fig.suptitle("Phase 9 — false negatives by AI generator (test)", y=1.01)
fig.tight_layout()
fig.savefig(FIG / "fig_error_by_generator.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Error overlap and complementarity
# ---------------------------------------------------------------------------
base = None
err = {}
score = {}
for eid, short in MODELS:
    d = test_store[short].sort_values("image_id").reset_index(drop=True)
    if base is None:
        base = d[["image_id", "sample_idx", "label_a", "label_b", "generator_name"]].copy()
    else:
        if not base["image_id"].equals(d["image_id"]):
            raise RuntimeError("test image order differs across models")
    pred = d["raw_score"].to_numpy() >= thresholds[short]
    y = d["label_a"].to_numpy()
    err[short] = pred != y
    score[short] = d["raw_score"].to_numpy()

err_df = pd.DataFrame(err)
for i, (a, _) in enumerate(MODELS):
    for b, _ in MODELS[i + 1:]:
        pass

overlap_rows: list[dict[str, Any]] = []
for i, (ea, sa) in enumerate(MODELS):
    for eb, sb in MODELS[i + 1:]:
        both = err[sa] & err[sb]
        either = err[sa] | err[sb]
        phi = float(pearsonr(err[sa].astype(int), err[sb].astype(int))[0])
        overlap_rows.append(
            {
                "model_a": sa,
                "model_b": sb,
                "errors_a": int(err[sa].sum()),
                "errors_b": int(err[sb].sum()),
                "both_error": int(both.sum()),
                "only_a_error": int((err[sa] & ~err[sb]).sum()),
                "only_b_error": int((err[sb] & ~err[sa]).sum()),
                "either_error": int(either.sum()),
                "jaccard": float(both.sum() / either.sum()),
                "phi_correlation": phi,
                "both_fp": int((err[sa] & err[sb] & (base.label_a.to_numpy() == 0)).sum()),
                "both_fn": int((err[sa] & err[sb] & (base.label_a.to_numpy() == 1)).sum()),
                "mixed_fp_fn": int((err[sa] ^ err[sb]).sum() - (err[sa] & ~err[sb]).sum() * 0),
                "spearman_all": float(spearmanr(score[sa], score[sb])[0]),
                "spearman_real": float(spearmanr(score[sa][base.label_a.to_numpy() == 0], score[sb][base.label_a.to_numpy() == 0])[0]),
                "spearman_ai": float(spearmanr(score[sa][base.label_a.to_numpy() == 1], score[sb][base.label_a.to_numpy() == 1])[0]),
            }
        )
# fix mixed_fp_fn definition explicitly
for row in overlap_rows:
    a = row["model_a"]; b = row["model_b"]
    y = base.label_a.to_numpy()
    row["mixed_fp_fn"] = int(((err[a] & ~err[b] & (y == 0)) | (err[b] & ~err[a] & (y == 1)) | (err[a] & ~err[b] & (y == 1)) | (err[b] & ~err[a] & (y == 0))).sum())

pd.DataFrame(overlap_rows).to_csv(TAB / "error_overlap_pairwise.csv", index=False)

pattern_rows: list[dict[str, Any]] = []
for idx, row in base.iterrows():
    mask = tuple(bool(err[s][idx]) for _, s in MODELS)
    pattern_rows.append({"pattern": "".join("1" if x else "0" for x in mask), **row.to_dict()})
pat_df = pd.DataFrame(pattern_rows)
pat_counts = pat_df.groupby("pattern").size().rename("n").reset_index()
pat_counts["exactly_k_models_wrong"] = pat_counts["pattern"].str.count("1")
pat_counts["models_wrong"] = pat_counts["pattern"].map(lambda p: ";".join([SHORT[m] for m, c in zip([x[0] for x in MODELS], p) if c == "1"]))
pat_counts.to_csv(TAB / "error_overlap_patterns.csv", index=False)

pattern_gen = (
    pat_df.groupby(["pattern", "generator_name"]).size().rename("n").reset_index()
)
pattern_gen.to_csv(TAB / "error_overlap_patterns_by_generator.csv", index=False)

# ensemble diagnostics
y = base.label_a.to_numpy()
pred_mat = np.vstack([(score[s] >= thresholds[s]).astype(int) for _, s in MODELS])
majority = (pred_mat.sum(axis=0) >= 2).astype(int)
mean_score = np.mean(np.vstack([score[s] for _, s in MODELS]), axis=0)
mean_logit = np.mean(np.vstack([logit(score[s]) for _, s in MODELS]), axis=0)
all_wrong = np.all(np.vstack(list(err.values())), axis=0)
ens_rows = [
    {
        "combination": "majority_vote_at_frozen_thresholds",
        **metric_row(y, majority.astype(float), 0.5),
        "roc_auc": float(roc_auc_score(y, majority)),
        "pr_auc": float(average_precision_score(y, majority)),
    },
    {
        "combination": "mean_raw_score_AUC_only",
        "n": int(len(y)),
        "roc_auc": float(roc_auc_score(y, mean_score)),
        "pr_auc": float(average_precision_score(y, mean_score)),
    },
    {
        "combination": "mean_logit_AUC_only",
        "n": int(len(y)),
        "roc_auc": float(roc_auc_score(y, mean_logit)),
        "pr_auc": float(average_precision_score(y, mean_logit)),
    },
]
pd.DataFrame(ens_rows).to_csv(TAB / "diagnostic_ensemble.csv", index=False)

complement_rows = []
for eid, short in MODELS:
    others = [s for _, s in MODELS if s != short]
    unique_correct = (~err[short]) & np.all(np.vstack([err[o] for o in others]), axis=0)
    unique_error = err[short] & np.all(np.vstack([~err[o] for o in others]), axis=0)
    complement_rows.append(
        {
            "model": short,
            "correct_where_other_two_wrong": int(unique_correct.sum()),
            "wrong_where_other_two_correct": int(unique_error.sum()),
            "errors": int(err[short].sum()),
        }
    )
pd.DataFrame(complement_rows).to_csv(TAB / "error_complementarity.csv", index=False)

# overlap figure
fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9))
order = sorted(pat_counts["pattern"])
axes[0].bar(order, pat_counts.set_index("pattern").loc[order, "n"].to_numpy(), color="#6c757d")
axes[0].set_yscale("log")
axes[0].set_ylabel("images (log)")
axes[0].set_xlabel("error pattern (MLP-small, MLP-large, XGB)")
axes[0].set_title("Exact cross-model error patterns")
for tick in axes[0].get_xticklabels():
    tick.set_rotation(0)
mat = np.zeros((3, 3))
for i, (ea, sa) in enumerate(MODELS):
    for j, (eb, sb) in enumerate(MODELS):
        mat[i, j] = pearsonr(err[sa].astype(int), err[sb].astype(int))[0] if i != j else 1.0
im = axes[1].imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
axes[1].set_xticks(range(3)); axes[1].set_xticklabels([s for _, s in MODELS], rotation=20)
axes[1].set_yticks(range(3)); axes[1].set_yticklabels([s for _, s in MODELS])
for i in range(3):
    for j in range(3):
        axes[1].text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=9, color="black")
axes[1].set_title("Phi correlation of binary errors")
fig.colorbar(im, ax=axes[1], fraction=.046, pad=.04)
fig.tight_layout()
fig.savefig(FIG / "fig_error_overlap.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Image metadata and error associations (test only)
# ---------------------------------------------------------------------------
scan = pd.read_parquet(ROOT / "outputs" / "phase4_diagnostics" / "image_scan.parquet")
scan_test = scan[scan["split"] == "test"].reset_index(drop=True)
assert len(scan_test) == len(base) == 45000
assert np.array_equal(scan_test["label_a"].to_numpy(), base["label_a"].to_numpy())
assert np.array_equal(scan_test["label_b"].to_numpy(), base["label_b"].to_numpy())
meta = pd.concat([base.reset_index(drop=True), scan_test.drop(columns=["split", "label_a", "label_b"])], axis=1)
meta["pixels"] = meta["width"] * meta["height"]
meta["aspect"] = meta["width"] / meta["height"]
meta["is_square"] = meta["width"] == meta["height"]

char_rows = []
for g, sub in meta.groupby("generator_name"):
    char_rows.append(
        {
            "generator": g,
            "n": int(len(sub)),
            "median_width": float(sub["width"].median()),
            "median_height": float(sub["height"].median()),
            "min_width": int(sub["width"].min()),
            "max_width": int(sub["width"].max()),
            "pct_square": float(sub["is_square"].mean()),
            "median_bytes": float(sub["byte_len"].median()),
            "formats": ";".join(sorted(sub["format"].unique())),
            "q0_sum_unique": int(sub["q0_sum"].nunique()),
            "n_qtables_unique": ";".join(str(x) for x in sorted(sub["n_qtables"].unique())),
        }
    )
pd.DataFrame(char_rows).to_csv(TAB / "test_image_characteristics.csv", index=False)

meta_rows = []
for eid, short in MODELS:
    e = err[short]
    for scope, smask in (("All", np.ones(len(meta), bool)), ("Real", meta.label_a.to_numpy() == 0), ("AI", meta.label_a.to_numpy() == 1)):
        for status, emask in (("correct", ~e), ("error", e)):
            m = smask & emask
            if not m.any():
                continue
            meta_rows.append(
                {
                    "model": short,
                    "scope": scope,
                    "status": status,
                    "n": int(m.sum()),
                    "error_rate": float(e[smask].mean()) if status == "correct" else float("nan"),
                    "median_width": float(meta.loc[m, "width"].median()),
                    "median_height": float(meta.loc[m, "height"].median()),
                    "pct_square": float(meta.loc[m, "is_square"].mean()),
                    "median_bytes": float(meta.loc[m, "byte_len"].median()),
                    "median_q0_sum": float(meta.loc[m, "q0_sum"].median()),
                }
            )
pd.DataFrame(meta_rows).to_csv(TAB / "error_metadata_associations.csv", index=False)

quart_rows = []
for eid, short in MODELS:
    e = err[short]
    for scope, smask in (("Real", meta.label_a.to_numpy() == 0), ("AI", meta.label_a.to_numpy() == 1)):
        for var in ("byte_len", "pixels"):
            vals = meta.loc[smask, var]
            try:
                q = pd.qcut(vals, 4, duplicates="drop")
            except ValueError:
                continue
            tmp = pd.DataFrame({"err": e[smask], "q": q})
            for interval, sub in tmp.groupby("q", observed=False):
                if len(sub) == 0:
                    continue
                quart_rows.append(
                    {
                        "model": short,
                        "scope": scope,
                        "variable": var,
                        "quartile": str(interval),
                        "n": int(len(sub)),
                        "error_rate": float(sub["err"].mean()),
                    }
                )
pd.DataFrame(quart_rows).to_csv(TAB / "error_metadata_quartiles.csv", index=False)

# error rates by generator and model
gen_err_rows = []
for eid, short in MODELS:
    for g in ["Real"] + GENS:
        m = meta["generator_name"].to_numpy() == g
        gen_err_rows.append(
            {
                "model": short,
                "generator": g,
                "n": int(m.sum()),
                "errors": int(err[short][m].sum()),
                "error_rate": float(err[short][m].mean()),
            }
        )
pd.DataFrame(gen_err_rows).to_csv(TAB / "test_error_by_generator.csv", index=False)

# metadata quartile figure
fig, axes = plt.subplots(3, 2, figsize=(10.8, 9.6), sharex="col")
for i, (eid, short) in enumerate(MODELS):
    for j, (scope, var) in enumerate((("Real", "byte_len"), ("AI", "byte_len"))):
        sub = pd.DataFrame(quart_rows)
        sub = sub[(sub.model == short) & (sub.scope == scope) & (sub.variable == var)]
        ax = axes[i, j]
        ax.bar(range(len(sub)), sub["error_rate"], color="#4c72b0" if scope == "Real" else "#c44e52", alpha=.8)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([x.split(",")[0].replace("(", "").replace("[", "") for x in sub["quartile"]], rotation=25, fontsize=6)
        ax.set_ylabel("error rate")
        ax.set_title(f"{short} — {scope} — file-size quartile")
fig.tight_layout()
fig.savefig(FIG / "fig_error_metadata_quartiles.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 7. Existing data-fraction evidence (XGBoost only; no new training)
# ---------------------------------------------------------------------------
vv = pd.read_csv(P7 / "validation_vs_test.csv")
frac_ids = {
    "forensic_xgb_default_b111_r256_f50": 0.50,
    "forensic_xgb_default_b111_r256_f75": 0.75,
    "forensic_xgb_default_b111_r256_f100": 1.00,
}
frac = vv[vv.experiment_id.isin(frac_ids)].copy()
frac["train_fraction"] = frac["experiment_id"].map(frac_ids)
frac = frac.sort_values("train_fraction")
frac[[
    "experiment_id", "train_fraction", "threshold", "val_roc_auc_full", "test_roc_auc",
    "delta_roc_auc", "val_balanced_accuracy_full", "test_balanced_accuracy",
    "val_recall_full", "test_recall", "val_f1_score_full", "test_f1_score",
]].to_csv(TAB / "training_fraction_evidence_xgb.csv", index=False)

fig, ax1 = plt.subplots(figsize=(5.2, 3.6))
ax1.plot(frac["train_fraction"] * 100, frac["val_roc_auc_full"], marker="o", label="validation AUC", color="#1f77b4")
ax1.plot(frac["train_fraction"] * 100, frac["test_roc_auc"], marker="s", label="test AUC", color="#d62728")
ax1.set_xlabel("training fraction (%)")
ax1.set_ylabel("ROC-AUC")
ax1.set_title("Existing XGBoost data-fraction evidence")
ax1.legend()
fig.tight_layout()
fig.savefig(FIG / "fig_xgb_data_fraction.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 8. Provenance / headline summary
# ---------------------------------------------------------------------------
phase8_verification = read_json(P8 / "verification.json")
phase7_verification = read_json(P7 / "verification.json")
summary = {
    "phase": 9,
    "scope": "read-only training-dynamics, generalisation, error and documentation audit",
    "models": [s for _, s in MODELS],
    "frozen_thresholds": thresholds,
    "training_population": phase8_verification.get("training_population", phase8_verification),
    "phase7_verification": phase7_verification,
    "threshold_diagnostics": threshold_diag_rows,
    "training_history_summary": summary_rows,
    "notes": [
        "No model, threshold, checkpoint, feature, config, dataset or prediction artifact was modified.",
        "Per-epoch AUC/accuracy were not logged by the Phase 6 trainers; they are therefore not reconstructed without retraining.",
        "Test-optimal thresholds in threshold_diagnostic.csv are retrospective diagnostics only and are not candidates.",
    ],
}
write_json(OUT / "phase9_summary.json", summary)

manifest = []
manifest_path = OUT / "file_manifest.csv"
for p in sorted(OUT.rglob("*")):
    if p.is_file() and p != manifest_path:
        manifest.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)})
pd.DataFrame(manifest).to_csv(manifest_path, index=False)

print("Phase 9 analysis complete")
print(pd.DataFrame(summary_rows)[["model", "best_epoch_from_history", "checkpoint_epoch", "final_minus_best_val_loss", "early_stopped", "parameter_count"]].to_string(index=False))
print("\nMetrics")
print(metrics_df[["model", "split", "roc_auc", "balanced_accuracy", "recall", "fpr"]].to_string(index=False))
print("\nThresholds")
print(pd.DataFrame(threshold_diag_rows).to_string(index=False))
print("\nError overlap")
print(pd.DataFrame(overlap_rows).to_string(index=False))
print("\nPatterns")
print(pat_counts.to_string(index=False))
print("\nEnsemble")
print(pd.DataFrame(ens_rows).to_string(index=False))
print("\nPer-generator test")
print(gen_df[(gen_df.split == "test") & (gen_df.generator.isin(GENS))][["model", "generator", "roc_auc", "fnr"]].to_string(index=False))
