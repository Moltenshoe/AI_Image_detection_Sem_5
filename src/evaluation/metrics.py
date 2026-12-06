"""Phase 5 — Block 4 Evaluation Metrics & Validation-Only Threshold Selection."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Compute True Positive Rate at a fixed False Positive Rate ceiling."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0
    return float(tpr[idx[-1]])


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute complete binary classification metrics using continuous scores + frozen threshold."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_score >= float(threshold)).astype(np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fpr_real = float(fp / max(fp + tn, 1))
    fnr_ai = float(fn / max(fn + tp, 1))

    has_both = len(np.unique(y_true)) >= 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both else float("nan")

    return {
        "num_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tpr_at_1pct_fpr": compute_tpr_at_fpr(y_true, y_score, 0.01),
        "tpr_at_5pct_fpr": compute_tpr_at_fpr(y_true, y_score, 0.05),
        "fpr_real": fpr_real,
        "fnr_ai": fnr_ai,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
    }


def select_threshold_on_validation(
    y_true: np.ndarray,
    y_score: np.ndarray,
    split: str = "validation",
    criterion: str = "balanced_accuracy",
) -> Dict[str, Any]:
    """Select classification threshold exclusively on validation data.

    Raises ValueError if called with split='test' to prevent test-set leakage.
    """
    if split != "validation":
        raise ValueError(
            f"Threshold selection is ONLY permitted on 'validation' split, got '{split}'."
        )
    if criterion not in ("balanced_accuracy", "youden_j", "f1"):
        raise ValueError(
            f"Unsupported threshold criterion '{criterion}'. "
            "Use 'balanced_accuracy', 'youden_j', or 'f1'."
        )

    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        raise ValueError("Validation data must contain both real (0) and AI (1) samples.")

    unique_scores = np.unique(y_score)
    if len(unique_scores) == 1:
        candidates = unique_scores
    elif len(unique_scores) > 2000:
        grid = np.quantile(unique_scores, np.linspace(0.0, 1.0, 2000))
        candidates = 0.5 * (grid[:-1] + grid[1:])
    else:
        candidates = 0.5 * (unique_scores[:-1] + unique_scores[1:])

    best_thr = float(candidates[0])
    best_val = -float("inf")

    for thr in candidates:
        preds = (y_score >= thr).astype(np.int64)
        if criterion == "balanced_accuracy":
            val = float(balanced_accuracy_score(y_true, preds))
        elif criterion == "f1":
            val = float(f1_score(y_true, preds, zero_division=0))
        else:
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            tpr = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            val = float(tpr - fpr)

        if val > best_val:
            best_val = val
            best_thr = float(thr)

    return {
        "threshold": best_thr,
        "criterion": criterion,
        "validation_criterion_value": best_val,
        "split": "validation",
    }
