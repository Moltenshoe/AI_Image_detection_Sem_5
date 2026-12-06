"""Phase 5 — Block 4 Visualizations for Training, Evaluation, and Comparison."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_training_curves(history: List[Dict[str, Any]], out_path: str) -> Optional[str]:
    if not history:
        return None
    epochs = [h["epoch"] for h in history]
    train_losses = [h.get("train_loss", float("nan")) for h in history]
    val_losses = [h.get("val_loss", float("nan")) for h in history]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    if not all(np.isnan(train_losses)):
        ax.plot(epochs, train_losses, marker="o", label="Train Loss")
    if not all(np.isnan(val_losses)):
        ax.plot(epochs, val_losses, marker="s", label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss Curves")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curve(
    y_true: np.ndarray, y_score: np.ndarray, roc_auc: float, out_path: str, title: str = "ROC Curve"
) -> Optional[str]:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pr_curve(
    y_true: np.ndarray, y_score: np.ndarray, pr_auc: float, out_path: str, title: str = "Precision-Recall Curve"
) -> Optional[str]:
    if len(np.unique(y_true)) < 2:
        return None
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm_2x2: List[List[int]], out_path: str, title: str = "Confusion Matrix"
) -> str:
    arr = np.asarray(cm_2x2, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)
    labels = ["Real (0)", "AI (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_score_distribution(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float, out_path: str, title: str = "Prediction Score Distribution"
) -> str:
    real_scores = y_score[y_true == 0]
    ai_scores = y_score[y_true == 1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if len(real_scores) > 0:
        ax.hist(real_scores, bins=40, alpha=0.6, density=True, label="Real (0)", color="tab:blue")
    if len(ai_scores) > 0:
        ax.hist(ai_scores, bins=40, alpha=0.6, density=True, label="AI (1)", color="tab:orange")
    ax.axvline(threshold, color="red", linestyle="--", lw=1.5, label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Predicted Score P(AI)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_generator_performance(
    gen_records: List[Dict[str, Any]], out_path: str, title: str = "Per-Generator Detection Performance"
) -> Optional[str]:
    if not gen_records:
        return None
    df = pd.DataFrame(gen_records)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    ax.bar(x, df["accuracy"], color="tab:cyan", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(df["generator_name"], rotation=25, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Accuracy / Recall")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_experiment_comparison(
    comp_df: pd.DataFrame, out_path: str, metric: str = "val_roc_auc"
) -> Optional[str]:
    if comp_df.empty or metric not in comp_df.columns:
        return None
    sub = comp_df.dropna(subset=[metric]).copy()
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(max(7, len(sub) * 0.8), 5))
    x = np.arange(len(sub))
    ax.bar(x, sub[metric].astype(float), color="tab:purple", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["experiment_id"], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(metric)
    ax.set_title(f"Experiment Comparison ({metric})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
