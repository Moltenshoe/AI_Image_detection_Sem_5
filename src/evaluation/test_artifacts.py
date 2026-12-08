"""Shared Block 4 Test-Evaluation Artifact Writer for All Four test_run.py Entry Points.

Reuses existing Block 4 metrics, analysis, and visualization functions without
duplicating metric calculations. Produces a uniform output directory under
`outputs/evaluation/<pipeline>/<experiment_id>/`:
  - metrics.json
  - predictions.parquet
  - per_generator_metrics.csv
  - confusion_matrix.png
  - roc_curve.png
  - precision_recall_curve.png
  - score_distribution.png
  - report.md
"""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.evaluation.analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from src.evaluation.metrics import compute_binary_metrics, compute_tpr_at_fpr
from src.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_per_generator_performance,
    plot_pr_curve,
    plot_roc_curve,
    plot_score_distribution,
)
from src.training.resource_safety import (
    atomic_write_json,
    atomic_write_parquet,
    validate_prediction_dataframe,
)


def get_software_versions() -> Dict[str, Optional[str]]:
    import torch

    versions: Dict[str, Optional[str]] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
    }
    for pkg in ("torchvision", "sklearn", "lightgbm", "xgboost", "catboost", "psutil"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            versions[pkg] = None
    return versions


def prepare_evaluation_dir(out_dir: str, overwrite: bool = False) -> str:
    """Create evaluation output directory and prevent accidental overwrites."""
    abs_dir = os.path.abspath(out_dir)
    metrics_path = os.path.join(abs_dir, "metrics.json")
    if os.path.isfile(metrics_path) and not overwrite:
        raise FileExistsError(
            f"Evaluation results already exist at '{abs_dir}'. "
            "Set OVERWRITE_EXISTING = True (or pass --overwrite) or choose a new output directory."
        )
    os.makedirs(abs_dir, exist_ok=True)
    return abs_dir


def save_standard_test_outputs(
    out_dir: str,
    experiment_id: str,
    pipeline: str,
    pred_df: pd.DataFrame,
    frozen_threshold: float,
    checkpoint_identity: Dict[str, Any],
    config_dict: Dict[str, Any],
    seed: Optional[int] = None,
    split: str = "test",
    extra_sections: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Block 4 test metrics, plots, CSV, Parquet, JSON, and Markdown report."""
    abs_dir = os.path.abspath(out_dir)
    os.makedirs(abs_dir, exist_ok=True)

    std_df = validate_prediction_dataframe(pred_df, expected_split=split)
    y_true = std_df["label_a"].to_numpy(dtype=np.int64)
    y_score = std_df["raw_score"].to_numpy(dtype=np.float64)
    thr = float(frozen_threshold)

    metrics = compute_binary_metrics(y_true, y_score, threshold=thr)
    metrics["tpr_at_10pct_fpr"] = compute_tpr_at_fpr(y_true, y_score, 0.10)
    metrics["ai_prevalence"] = float(np.mean(y_true == 1)) if len(y_true) else float("nan")
    eval_df = std_df.rename(columns={"raw_score": "score"})
    real_vs_ai = analyze_real_vs_ai(eval_df, thr)
    real_sub = eval_df[eval_df["label_a"] == 0]
    gen_records = analyze_by_generator(eval_df, thr)
    for record in gen_records:
        group = eval_df[eval_df["generator_name"].astype(str) == record["generator_name"]]
        labels = group["label_a"].to_numpy(dtype=np.int64)
        predictions = (group["score"].to_numpy(dtype=np.float64) >= thr).astype(np.int64)
        if record["label_a"] == 1:
            record["ai_recall_tpr"] = float(np.mean(predictions == 1)) if len(labels) else float("nan")
            real_predictions = (real_sub["score"].to_numpy(dtype=np.float64) >= thr).astype(np.int64)
            record["real_specificity_tnr"] = float(np.mean(real_predictions == 0)) if len(real_predictions) else float("nan")
        else:
            record["ai_recall_tpr"] = None
            record["real_specificity_tnr"] = float(np.mean(predictions == 0)) if len(labels) else float("nan")
    ai_gen_records = [r for r in gen_records if r["label_a"] == 1]
    gen_macro = {
        "generator_count": len(ai_gen_records),
        "mean_roc_auc": float(np.nanmean([r["roc_auc_vs_real"] for r in ai_gen_records])) if ai_gen_records else float("nan"),
        "mean_ai_recall_tpr": float(np.nanmean([r["ai_recall_tpr"] for r in ai_gen_records])) if ai_gen_records else float("nan"),
        "real_specificity_tnr": float(np.nanmean([r["real_specificity_tnr"] for r in ai_gen_records])) if ai_gen_records else float("nan"),
        "worst_generator_roc_auc": float(np.nanmin([r["roc_auc_vs_real"] for r in ai_gen_records])) if ai_gen_records else float("nan"),
        "worst_generator_ai_recall_tpr": float(np.nanmin([r["ai_recall_tpr"] for r in ai_gen_records])) if ai_gen_records else float("nan"),
    }
    errors = analyze_errors(eval_df, thr)

    # Save standardized predictions.parquet
    pred_path = os.path.join(abs_dir, "predictions.parquet")
    atomic_write_parquet(std_df, pred_path)

    # Save per_generator_metrics.csv
    gen_df = pd.DataFrame(gen_records)
    gen_csv_path = os.path.join(abs_dir, "per_generator_metrics.csv")
    tmp_csv = f"{gen_csv_path}.tmp"
    gen_df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, gen_csv_path)

    # Generate Block 4 visualizations
    plots: Dict[str, Optional[str]] = {
        "confusion_matrix": plot_confusion_matrix(
            metrics["confusion_matrix"]["matrix"],
            os.path.join(abs_dir, "confusion_matrix.png"),
            title=f"{experiment_id} ({split} CM)",
        ),
        "roc_curve": plot_roc_curve(
            y_true,
            y_score,
            metrics["roc_auc"],
            os.path.join(abs_dir, "roc_curve.png"),
            title=f"{experiment_id} ({split} ROC)",
        ),
        "precision_recall_curve": plot_pr_curve(
            y_true,
            y_score,
            metrics["pr_auc"],
            os.path.join(abs_dir, "precision_recall_curve.png"),
            title=f"{experiment_id} ({split} PR)",
        ),
        "score_distribution": plot_score_distribution(
            y_true,
            y_score,
            thr,
            os.path.join(abs_dir, "score_distribution.png"),
            title=f"{experiment_id} ({split} Scores)",
        ),
        "per_generator": plot_per_generator_performance(
            gen_records,
            os.path.join(abs_dir, "per_generator.png"),
            title=f"{experiment_id} ({split} Per-Generator)",
        ),
    }

    payload: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "pipeline": pipeline,
        "split": split,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": seed,
        "frozen_threshold": thr,
        "checkpoint_identity": checkpoint_identity,
        "config": config_dict,
        "software_versions": get_software_versions(),
        "metrics": metrics,
        "real_vs_ai": real_vs_ai,
        "per_generator": gen_records,
        "per_generator_macro": gen_macro,
        "error_analysis": errors,
        "plots": plots,
        "predictions_path": pred_path,
        "per_generator_csv_path": gen_csv_path,
    }
    if extra_sections:
        payload.update(extra_sections)

    metrics_path = os.path.join(abs_dir, "metrics.json")
    atomic_write_json(payload, metrics_path)

    # Generate Markdown report
    report_path = os.path.join(abs_dir, "report.md")
    lines: List[str] = [
        f"# Test Evaluation Report — `{experiment_id}`",
        "",
        f"- **Pipeline:** `{pipeline}`",
        f"- **Split:** `{split}`",
        f"- **Samples:** `{metrics['num_samples']}`",
        f"- **Evaluation population:** `{(extra_sections or {}).get('evaluation_population', 'official test split')}`",
        f"- **Frozen Validation Threshold:** `{thr:.6f}`",
        f"- **Seed:** `{seed}`",
        f"- **Evaluated At:** `{payload['evaluated_at']}`",
        "",
        "## Overall Test Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Balanced Accuracy | {metrics['balanced_accuracy']:.4f} |",
        f"| Precision | {metrics['precision']:.4f} |",
        f"| Recall | {metrics['recall']:.4f} |",
        f"| F1-Score | {metrics['f1_score']:.4f} |",
        f"| ROC-AUC | {metrics['roc_auc']:.4f} |",
        f"| PR-AUC | {metrics['pr_auc']:.4f} |",
        f"| TPR @ 1% FPR | {metrics['tpr_at_1pct_fpr']:.4f} |",
        f"| TPR @ 5% FPR | {metrics['tpr_at_5pct_fpr']:.4f} |",
        f"| FPR (Real) | {metrics['fpr_real']:.4f} |",
        f"| FNR (AI) | {metrics['fnr_ai']:.4f} |",
        "",
        "## Per-Generator Results",
        "",
        "| Generator | Label | Count | Accuracy | Mean Score | ROC-AUC vs Real | PR-AUC vs Real |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in gen_records:
        roc_s = f"{g['roc_auc_vs_real']:.4f}" if not np.isnan(g["roc_auc_vs_real"]) else "—"
        pr_s = f"{g['pr_auc_vs_real']:.4f}" if not np.isnan(g["pr_auc_vs_real"]) else "—"
        lines.append(
            f"| {g['generator_name']} | {g['label_a']} | {g['count']} | "
            f"{g['accuracy']:.4f} | {g['mean_score']:.4f} | {roc_s} | {pr_s} |"
        )
    lines.extend(["", "## Error Analysis", ""])
    lines.append(f"- **False Positives (Real -> AI):** {errors['false_positive_count']}")
    lines.append(f"- **False Negatives (AI -> Real):** {errors['false_negative_count']}")
    lines.append("")

    tmp_md = f"{report_path}.tmp"
    with open(tmp_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    os.replace(tmp_md, report_path)
    payload["report_path"] = report_path
    return payload
