"""Unified Three-Pipeline Late-Fusion Evaluation & Complementarity Analysis.

Compares:
    - Best Forensics model
    - Best RGB model
    - Best AE model
    - Equal-weight fusion (1/3, 1/3, 1/3)
    - Learned weighted fusion (w_f + w_r + w_a = 1)
    - Logistic regression stacking

Computes pairwise prediction agreement, score correlation (Pearson & Spearman),
error overlap, unique false positives/negatives, samples detected by only one
pipeline, and samples missed by all three pipelines.
"""

from __future__ import annotations

import json
import os
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.evaluation.analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from src.evaluation.metrics import compute_binary_metrics, select_threshold_on_validation
from src.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_per_generator_performance,
    plot_pr_curve,
    plot_roc_curve,
    plot_score_distribution,
)

from .late_fusion import (
    CalibrationMethod,
    FusionMethodName,
    UnifiedLateFusionEnsemble,
    get_fusion_validation_partitions,
)

FUSION_METHODS: Tuple[FusionMethodName, ...] = (
    "equal_weight",
    "learned_weighted",
    "logistic_stacking",
)


def compute_complementarity_analysis(
    aligned_df: pd.DataFrame,
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """Compute pairwise agreement, score correlation, and unique/shared error analysis."""
    y_true = aligned_df["label_a"].to_numpy(dtype=np.int64)
    n_total = int(len(y_true))

    score_cols = {
        "forensic": "score_forensic",
        "rgb": "score_rgb",
        "ae": "score_ae",
    }
    preds: Dict[str, np.ndarray] = {}
    correct: Dict[str, np.ndarray] = {}
    fp_masks: Dict[str, np.ndarray] = {}
    fn_masks: Dict[str, np.ndarray] = {}

    for name, col in score_cols.items():
        s = aligned_df[col].to_numpy(dtype=np.float64)
        p = (s >= float(thresholds[name])).astype(np.int64)
        preds[name] = p
        correct[name] = p == y_true
        fp_masks[name] = (y_true == 0) & (p == 1)
        fn_masks[name] = (y_true == 1) & (p == 0)

    pairwise: Dict[str, Dict[str, float]] = {}
    for p1, p2 in combinations(("forensic", "rgb", "ae"), 2):
        s1 = aligned_df[score_cols[p1]].to_numpy(dtype=np.float64)
        s2 = aligned_df[score_cols[p2]].to_numpy(dtype=np.float64)
        pear = float(pearsonr(s1, s2).statistic) if np.std(s1) > 0 and np.std(s2) > 0 else float("nan")
        spear = float(spearmanr(s1, s2).statistic) if np.std(s1) > 0 and np.std(s2) > 0 else float("nan")
        agreement = float(np.mean(preds[p1] == preds[p2]))
        both_wrong = float(np.mean((~correct[p1]) & (~correct[p2])))
        pairwise[f"{p1}_vs_{p2}"] = {
            "prediction_agreement": agreement,
            "pearson_correlation": pear,
            "spearman_correlation": spear,
            "error_overlap_rate": both_wrong,
            "error_overlap_count": int(np.sum((~correct[p1]) & (~correct[p2]))),
        }

    unique_fp: Dict[str, int] = {}
    unique_fn: Dict[str, int] = {}
    unique_correct: Dict[str, int] = {}
    for name in ("forensic", "rgb", "ae"):
        others = [o for o in ("forensic", "rgb", "ae") if o != name]
        only_fp = fp_masks[name] & (~fp_masks[others[0]]) & (~fp_masks[others[1]])
        only_fn = fn_masks[name] & (~fn_masks[others[0]]) & (~fn_masks[others[1]])
        only_ok = correct[name] & (~correct[others[0]]) & (~correct[others[1]])
        unique_fp[name] = int(np.sum(only_fp))
        unique_fn[name] = int(np.sum(only_fn))
        unique_correct[name] = int(np.sum(only_ok))

    missed_by_all = int(np.sum((~correct["forensic"]) & (~correct["rgb"]) & (~correct["ae"])))
    correct_by_all = int(np.sum(correct["forensic"] & correct["rgb"] & correct["ae"]))

    return {
        "num_samples": n_total,
        "pairwise": pairwise,
        "unique_false_positives": unique_fp,
        "unique_false_negatives": unique_fn,
        "correctly_detected_by_only_one": unique_correct,
        "missed_by_all_three": missed_by_all,
        "correct_by_all_three": correct_by_all,
    }


def _evaluate_system(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    system_name: str,
    split: str,
    plots_dir: Optional[str] = None,
) -> Dict[str, Any]:
    y_true = df["label_a"].to_numpy(dtype=np.int64)
    metrics = compute_binary_metrics(y_true, scores, threshold=threshold)
    eval_df = df[["sample_idx", "image_id", "label_a", "label_b", "generator_name"]].copy()
    eval_df["score"] = scores

    real_vs_ai = analyze_real_vs_ai(eval_df, threshold)
    per_gen = analyze_by_generator(eval_df, threshold)
    errors = analyze_errors(eval_df, threshold)

    if plots_dir is not None:
        prefix = f"{split}_{system_name}"
        plot_roc_curve(y_true, scores, metrics["roc_auc"], os.path.join(plots_dir, f"{prefix}_roc.png"), title=f"{system_name} ({split} ROC)")
        plot_pr_curve(y_true, scores, metrics["pr_auc"], os.path.join(plots_dir, f"{prefix}_pr.png"), title=f"{system_name} ({split} PR)")
        plot_confusion_matrix(metrics["confusion_matrix"]["matrix"], os.path.join(plots_dir, f"{prefix}_cm.png"), title=f"{system_name} ({split} CM)")
        plot_score_distribution(y_true, scores, threshold, os.path.join(plots_dir, f"{prefix}_scores.png"), title=f"{system_name} ({split} Scores)")
        plot_per_generator_performance(per_gen, os.path.join(plots_dir, f"{prefix}_per_gen.png"), title=f"{system_name} ({split} Per-Gen)")

    return {
        "system": system_name,
        "split": split,
        "metrics": metrics,
        "real_vs_ai": real_vs_ai,
        "per_generator": per_gen,
        "error_analysis": errors,
    }


def run_late_fusion_from_aligned_dfs(
    cal_df: pd.DataFrame,
    thr_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    output_dir: str = "outputs/fusion",
    calibration_method: CalibrationMethod = "platt",
    threshold_criterion: str = "balanced_accuracy",
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit late-fusion ensembles on `cal_df`, freeze thresholds on `thr_df`, and
    optionally evaluate on `test_df`.
    """
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Select individual pipeline thresholds on thr_df (validation only)
    y_thr = thr_df["label_a"].to_numpy(dtype=np.int64)
    ind_thresholds: Dict[str, float] = {}
    for name, col in (("forensic", "score_forensic"), ("rgb", "score_rgb"), ("ae", "score_ae")):
        t_info = select_threshold_on_validation(
            y_thr, thr_df[col].to_numpy(dtype=np.float64), split="validation", criterion=threshold_criterion
        )
        ind_thresholds[name] = float(t_info["threshold"])

    # 2. Fit all 3 fusion methods on cal_df ONLY, freeze thresholds on thr_df ONLY
    ensembles: Dict[str, UnifiedLateFusionEnsemble] = {}
    fusion_thresholds: Dict[str, float] = {}
    for method in FUSION_METHODS:
        ens = UnifiedLateFusionEnsemble(
            fusion_method=method, calibration_method=calibration_method, seed=seed
        )
        ens.fit(cal_df)
        thr_scores = ens.predict_proba(thr_df)
        t_info = select_threshold_on_validation(
            y_thr, thr_scores, split="validation", criterion=threshold_criterion
        )
        ens.frozen_threshold = float(t_info["threshold"])
        ens.save(os.path.join(output_dir, f"fusion_{method}.pkl"))
        ensembles[method] = ens
        fusion_thresholds[method] = ens.frozen_threshold

    # 3. Validation (threshold_sel) comparison across all 6 systems + complementarity
    val_systems: Dict[str, Any] = {}
    for name, col in (("forensic", "score_forensic"), ("rgb", "score_rgb"), ("ae", "score_ae")):
        val_systems[name] = _evaluate_system(
            thr_df, thr_df[col].to_numpy(dtype=np.float64), ind_thresholds[name], name, "validation", plots_dir=plots_dir
        )
    for method in FUSION_METHODS:
        val_systems[method] = _evaluate_system(
            thr_df, ensembles[method].predict_proba(thr_df), fusion_thresholds[method], method, "validation", plots_dir=plots_dir
        )

    val_comp = compute_complementarity_analysis(thr_df, ind_thresholds)
    val_summary = {
        "split": "validation_threshold_sel",
        "calibration_method": calibration_method,
        "threshold_criterion": threshold_criterion,
        "cal_samples": int(len(cal_df)),
        "threshold_sel_samples": int(len(thr_df)),
        "individual_thresholds": ind_thresholds,
        "fusion_models": {m: ensembles[m].metadata_dict() for m in FUSION_METHODS},
        "systems": val_systems,
        "complementarity": val_comp,
    }
    with open(os.path.join(output_dir, "fusion_validation_results.json"), "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    out: Dict[str, Any] = {"validation": val_summary}

    # 4. Frozen-threshold test evaluation (only when test_df is explicitly provided)
    if test_df is not None:
        test_systems: Dict[str, Any] = {}
        for name, col in (("forensic", "score_forensic"), ("rgb", "score_rgb"), ("ae", "score_ae")):
            test_systems[name] = _evaluate_system(
                test_df, test_df[col].to_numpy(dtype=np.float64), ind_thresholds[name], name, "test", plots_dir=plots_dir
            )
        for method in FUSION_METHODS:
            test_systems[method] = _evaluate_system(
                test_df, ensembles[method].predict_proba(test_df), fusion_thresholds[method], method, "test", plots_dir=plots_dir
            )
        test_comp = compute_complementarity_analysis(test_df, ind_thresholds)
        test_summary = {
            "split": "test",
            "calibration_method": calibration_method,
            "test_samples": int(len(test_df)),
            "individual_thresholds": ind_thresholds,
            "fusion_models": {m: ensembles[m].metadata_dict() for m in FUSION_METHODS},
            "systems": test_systems,
            "complementarity": test_comp,
        }
        with open(os.path.join(output_dir, "fusion_test_results.json"), "w", encoding="utf-8") as f:
            json.dump(test_summary, f, indent=2)
        out["test"] = test_summary

    return out
