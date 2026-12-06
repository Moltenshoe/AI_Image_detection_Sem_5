"""Block 4 — Validation Threshold Selection, Test Evaluation, and Persistence.

Selects a classification threshold exclusively on validation predictions, freezes
it, evaluates both AEs on the unfiltered test split, and persists metrics,
score tables, ROC/PR/confusion plots, and a small sample of residual visuals.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from .inference import DualAEInference, _unpack_eval_batch
from .model import ConvolutionalAutoencoder


def _summarize_series(values: np.ndarray) -> Dict[str, float]:
    """Return summary statistics for a 1D numeric array."""
    if values.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"),
                "median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75)),
    }


def compute_class_error_stats(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute per-class reconstruction error and score distributions."""
    cols = columns if columns is not None else [
        c for c in ("error_real", "error_ai", "score",
                      "error_pixel_real", "error_pixel_ai", "score_pixel",
                      "error_feature_real", "error_feature_ai", "score_feature",
                      "score_hybrid")
        if c in df.columns
    ]
    stats: Dict[str, Any] = {}
    for cls_val, cls_name in [(0, "real"), (1, "ai")]:
        sub = df[df["label_a"] == cls_val]
        stats[cls_name] = {
            c: _summarize_series(sub[c].to_numpy()) for c in cols
        }
    return stats


def select_validation_threshold(
    val_df: pd.DataFrame,
    criterion: str = "balanced_accuracy",
    score_col: str = "score",
) -> Dict[str, Any]:
    """Select classification threshold on validation scores only.

    Predictions use `df[score_col] >= threshold` -> class 1 (AI).
    """
    if criterion not in ("balanced_accuracy", "youden_j"):
        raise ValueError(
            f"Unsupported threshold criterion '{criterion}'. "
            "Use 'balanced_accuracy' or 'youden_j'."
        )
    if score_col not in val_df.columns:
        raise ValueError(f"Column '{score_col}' not found in validation DataFrame.")

    y_true = val_df["label_a"].to_numpy(dtype=int)
    scores = val_df[score_col].to_numpy(dtype=float)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        raise ValueError("Validation set must contain both real (0) and AI (1) classes.")

    unique_scores = np.unique(scores)
    if len(unique_scores) == 1:
        candidates = unique_scores
    elif len(unique_scores) > 2000:
        grid = np.quantile(unique_scores, np.linspace(0.0, 1.0, 2000))
        candidates = 0.5 * (grid[:-1] + grid[1:])
    else:
        candidates = 0.5 * (unique_scores[:-1] + unique_scores[1:])

    best_thresh = float(candidates[0])
    best_metric = -float("inf")

    for thr in candidates:
        preds = (scores >= thr).astype(int)
        if criterion == "balanced_accuracy":
            val = float(balanced_accuracy_score(y_true, preds))
        else:
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            tpr = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            val = float(tpr - fpr)

        if val > best_metric:
            best_metric = val
            best_thresh = float(thr)

    val_preds = (scores >= best_thresh).astype(int)
    val_roc_auc = float(roc_auc_score(y_true, scores))
    val_pr_auc = float(average_precision_score(y_true, scores))
    val_bal_acc = float(balanced_accuracy_score(y_true, val_preds))
    tn, fp, fn, tp = confusion_matrix(y_true, val_preds, labels=[0, 1]).ravel()
    val_youden_j = float((tp / max(tp + fn, 1)) - (fp / max(fp + tn, 1)))

    separation_note = (
        "Meaningful validation separation observed."
        if val_roc_auc >= 0.60
        else "Weak or negligible validation separation observed (ROC-AUC < 0.60); "
             "threshold is recorded as-is without forced tuning."
    )

    return {
        "threshold": best_thresh,
        "criterion": criterion,
        "val_roc_auc": val_roc_auc,
        "val_pr_auc": val_pr_auc,
        "val_balanced_accuracy": val_bal_acc,
        "val_youden_j": val_youden_j,
        "val_error_stats": compute_class_error_stats(val_df),
        "separation_note": separation_note,
    }


def evaluate_with_frozen_threshold(
    df: pd.DataFrame,
    threshold: float,
    score_col: str = "score",
) -> Dict[str, Any]:
    """Apply frozen threshold to score table and compute full evaluation metrics."""
    if score_col not in df.columns:
        raise ValueError(f"Column '{score_col}' not found in DataFrame.")
    out_df = df.copy()
    scores = out_df[score_col].to_numpy(dtype=float)
    y_true = out_df["label_a"].to_numpy(dtype=int)
    preds = (scores >= threshold).astype(int)
    out_df["prediction"] = preds

    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, scores)) if has_both_classes else float("nan")
    pr_auc = (
        float(average_precision_score(y_true, scores)) if has_both_classes else float("nan")
    )
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()

    metrics = {
        "threshold": float(threshold),
        "num_samples": int(len(out_df)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "confusion_matrix": cm,
        "per_class_error_stats": compute_class_error_stats(out_df),
    }
    return {"metrics": metrics, "scored_df": out_df}


def save_score_table(df: pd.DataFrame, path: str) -> str:
    """Persist score table with required schema columns."""
    required_cols = [
        "sample_idx",
        "image_id",
        "split",
        "label_a",
        "error_real",
        "error_ai",
        "score",
        "prediction",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Score table missing required columns: {missing}")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ordered = df[required_cols]
    if path.endswith(".parquet"):
        ordered.to_parquet(path, index=False)
    else:
        ordered.to_csv(path, index=False)
    return path


def save_evaluation_plots(
    df: pd.DataFrame,
    out_dir: str,
    prefix: str = "test",
) -> List[str]:
    """Save ROC curve, PR curve, confusion matrix, and score/error distribution plots."""
    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    y_true = df["label_a"].to_numpy(dtype=int)
    scores = df["score"].to_numpy(dtype=float)
    preds = df["prediction"].to_numpy(dtype=int)

    # 1. Confusion matrix
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Real (0)", "AI (1)"])
    ax.set_yticks([0, 1], labels=["Real (0)", "AI (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{prefix.capitalize()} Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    cm_path = os.path.join(out_dir, f"{prefix}_confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved.append(cm_path)

    # 2. ROC & PR curves (only if both classes present)
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = roc_auc_score(y_true, scores)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{prefix.capitalize()} ROC Curve")
        ax.legend(loc="lower right")
        roc_path = os.path.join(out_dir, f"{prefix}_roc_curve.png")
        fig.tight_layout()
        fig.savefig(roc_path, dpi=150)
        plt.close(fig)
        saved.append(roc_path)

        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_auc = average_precision_score(y_true, scores)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rec, prec, label=f"PR-AUC = {pr_auc:.4f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{prefix.capitalize()} Precision-Recall Curve")
        ax.legend(loc="lower left")
        pr_path = os.path.join(out_dir, f"{prefix}_pr_curve.png")
        fig.tight_layout()
        fig.savefig(pr_path, dpi=150)
        plt.close(fig)
        saved.append(pr_path)

    # 3. Score distribution histogram
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(scores[y_true == 0], bins=30, alpha=0.6, label="Real (0)", density=True)
    ax.hist(scores[y_true == 1], bins=30, alpha=0.6, label="AI (1)", density=True)
    ax.set_xlabel("Decision Score: log(error_real + eps) - log(error_ai + eps)")
    ax.set_ylabel("Density")
    ax.set_title(f"{prefix.capitalize()} Score Distribution")
    ax.legend()
    dist_path = os.path.join(out_dir, f"{prefix}_score_distribution.png")
    fig.tight_layout()
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    saved.append(dist_path)

    return saved


@torch.no_grad()
def save_selected_residual_visualizations(
    real_ae: ConvolutionalAutoencoder,
    ai_ae: ConvolutionalAutoencoder,
    eval_loader: DataLoader,
    out_dir: str,
    max_per_class: int = 4,
    device: str = "auto",
) -> List[str]:
    """Save a small selected collection of reconstruction/residual visualizations."""
    os.makedirs(out_dir, exist_ok=True)
    infer = DualAEInference(real_ae=real_ae, ai_ae=ai_ae, device=device)

    saved_paths: List[str] = []
    counts = {0: 0, 1: 0}

    for batch in eval_loader:
        images, labels, _, image_ids, _ = _unpack_eval_batch(batch, default_split="eval")
        out = infer.score_batch(images, return_residuals=True)

        for i in range(images.size(0)):
            lbl = labels[i]
            if counts.get(lbl, max_per_class) >= max_per_class:
                continue

            orig = images[i].permute(1, 2, 0).numpy()
            rec_r = out["recon_real"][i].permute(1, 2, 0).numpy()
            res_r = out["residual_real"][i].mean(dim=0).numpy()
            rec_a = out["recon_ai"][i].permute(1, 2, 0).numpy()
            res_a = out["residual_ai"][i].mean(dim=0).numpy()

            fig, axes = plt.subplots(1, 5, figsize=(15, 3))
            axes[0].imshow(np.clip(orig, 0, 1))
            axes[0].set_title(f"Original ({image_ids[i]}, y={lbl})")
            axes[1].imshow(np.clip(rec_r, 0, 1))
            axes[1].set_title(f"Real AE Recon\nMSE={out['error_real'][i]:.4f}")
            axes[2].imshow(res_r, cmap="inferno")
            axes[2].set_title("Real AE |Residual|")
            axes[3].imshow(np.clip(rec_a, 0, 1))
            axes[3].set_title(f"AI AE Recon\nMSE={out['error_ai'][i]:.4f}")
            axes[4].imshow(res_a, cmap="inferno")
            axes[4].set_title("AI AE |Residual|")
            for ax in axes:
                ax.axis("off")

            vis_path = os.path.join(out_dir, f"sample_{image_ids[i]}_cls{lbl}.png")
            fig.tight_layout()
            fig.savefig(vis_path, dpi=120)
            plt.close(fig)
            saved_paths.append(vis_path)
            counts[lbl] += 1

        if counts[0] >= max_per_class and counts[1] >= max_per_class:
            break

    return saved_paths


def evaluate_by_generator(
    scored_df: pd.DataFrame,
    label_b_values: List[int],
    score_col: str = "score",
) -> Dict[str, Any]:
    """Report per-generator metrics against Real (label_b == 0) using audit metadata ONLY.

    Note: Defactify's train, validation, and test splits share the same 5 AI
    generator families (1..5), so per-generator metrics on test do NOT measure
    unseen-generator generalization.
    """
    if len(label_b_values) != len(scored_df):
        raise ValueError("label_b_values length must match scored_df length.")

    df = scored_df.copy()
    df["label_b"] = [int(v) for v in label_b_values]
    real_sub = df[df["label_b"] == 0]

    per_gen: Dict[str, Any] = {}
    for gen_id in sorted(g for g in df["label_b"].unique() if g != 0):
        gen_sub = df[df["label_b"] == gen_id]
        pair_df = pd.concat([real_sub, gen_sub], ignore_index=True)
        y_true = pair_df["label_a"].to_numpy(dtype=int)
        scores = pair_df[score_col].to_numpy(dtype=float)
        preds = pair_df["prediction"].to_numpy(dtype=int)
        has_both = len(np.unique(y_true)) == 2
        per_gen[f"generator_{gen_id}"] = {
            "num_ai_samples": int(len(gen_sub)),
            "roc_auc": float(roc_auc_score(y_true, scores)) if has_both else float("nan"),
            "pr_auc": float(average_precision_score(y_true, scores)) if has_both else float("nan"),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        }

    return {
        "note": "Defactify splits share overlapping generator families (1..5); "
                "this is not an unseen-generator evaluation.",
        "per_generator": per_gen,
    }


def build_ablation_summary(
    pixel_metrics: Optional[Dict[str, Any]] = None,
    feature_metrics: Optional[Dict[str, Any]] = None,
    hybrid_metrics: Optional[Dict[str, Any]] = None,
    pixel_perf: Optional[Dict[str, float]] = None,
    feature_perf: Optional[Dict[str, float]] = None,
    hybrid_perf: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Build structured ablation table comparing Pixel-only, Feature-only, and Hybrid."""
    rows: List[Dict[str, Any]] = []
    entries = [
        ("pixel_only", True, False, False, pixel_metrics, pixel_perf),
        ("feature_only", False, True, False, feature_metrics, feature_perf),
        ("hybrid", True, True, True, hybrid_metrics, hybrid_perf),
    ]
    for name, use_pix, use_feat, use_fus, metrics, perf in entries:
        if metrics is None:
            continue
        row: Dict[str, Any] = {
            "experiment": name,
            "pixel_aes": use_pix,
            "feature_aes": use_feat,
            "fusion_classifier": use_fus,
            "roc_auc": metrics.get("roc_auc"),
            "pr_auc": metrics.get("pr_auc"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "f1": metrics.get("f1"),
        }
        if perf is not None:
            row["seconds_per_image"] = perf.get("seconds_per_image")
            row["peak_gpu_mb"] = perf.get("peak_gpu_mb")
        rows.append(row)
    return rows
