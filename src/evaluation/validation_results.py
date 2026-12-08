"""Consistent validation-results assembly from ONE canonical prediction table.

Fixes the P1 artifact inconsistency where `validation_results.json` mixed two
score sources and two thresholds. Contract:

1. All metric groups derive from the same canonical prediction table
   (`sample_idx, image_id, split, label_a, label_b, generator_name, raw_score`).
2. The frozen threshold comes EXCLUSIVELY from the threshold-selection
   population, identified by exact `sample_idx` values.
3. Full-validation and threshold-selection metrics are preserved SEPARATELY in
   `metric_groups`, each recording its partition name and sample count.
4. Per-generator records identify their evaluation population.
5. Metric definitions are unchanged: the same `compute_binary_metrics`,
   `analyze_real_vs_ai`, `analyze_by_generator`, `analyze_errors`, and
   `select_threshold_on_validation` functions are used for both populations.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.training.resource_safety import PREDICTION_COLUMNS

from .analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from .metrics import compute_binary_metrics, select_threshold_on_validation

SCHEMA_VERSION = 2
FULL_POPULATION = "full_validation"


def _sample_id_hash(sample_ids: Sequence[int]) -> str:
    payload = ",".join(str(int(s)) for s in sorted(int(x) for x in sample_ids))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _normalize_pred_df(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the canonical columns and a `score` column."""
    df = pred_df.copy()
    if "score" not in df.columns and "raw_score" in df.columns:
        df["score"] = df["raw_score"]
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns and c != "raw_score"]
    if "score" not in df.columns or "sample_idx" not in df.columns or "label_a" not in df.columns:
        raise ValueError(
            f"Prediction table must contain sample_idx/label_a and score|raw_score; got {list(df.columns)}."
        )
    if missing:
        raise ValueError(f"Prediction table missing canonical columns: {missing}.")
    return df


def _population_records(
    df: pd.DataFrame,
    population: str,
    threshold: float,
) -> Dict[str, Any]:
    """Compute the full metric group for one evaluation population."""
    gen_records = analyze_by_generator(df, threshold)
    for rec in gen_records:
        rec["evaluation_population"] = population
        rec["population_num_samples"] = int(len(df))
        rec["threshold_used"] = float(threshold)
    return {
        "partition": population,
        "num_samples": int(len(df)),
        "sample_id_hash": _sample_id_hash(df["sample_idx"].to_numpy()),
        "metrics": compute_binary_metrics(
            df["label_a"].to_numpy(dtype=np.int64),
            df["score"].to_numpy(dtype=np.float64),
            threshold=threshold,
        ),
        "real_vs_ai": analyze_real_vs_ai(df, threshold),
        "per_generator": gen_records,
        "error_analysis": analyze_errors(df, threshold),
    }


def build_validation_results(
    pred_df: pd.DataFrame,
    *,
    experiment_id: str,
    pipeline: str,
    seed: int = 42,
    threshold_criterion: str = "balanced_accuracy",
    threshold_sel_ids: Optional[Iterable[int]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a self-consistent validation results dict from a canonical prediction table.

    `threshold_sel_ids` must be the exact `sample_idx` values of the designated
    threshold-selection partition (project-wide `threshold_sel`, 2,700 samples).
    When omitted or when no listed sample is present, the full table is the
    selection population and this is recorded explicitly.
    """
    df = _normalize_pred_df(pred_df)
    if df["sample_idx"].duplicated().any():
        raise ValueError("Canonical prediction table contains duplicate sample_idx values.")

    full_ids = df["sample_idx"].to_numpy(dtype=np.int64)

    sel_mask = np.zeros(len(df), dtype=bool)
    sel_partition = FULL_POPULATION
    if threshold_sel_ids is not None:
        sel_set = {int(s) for s in threshold_sel_ids}
        sel_mask = np.array([int(s) in sel_set for s in full_ids], dtype=bool)
        if sel_mask.any():
            sel_partition = f"threshold_sel_{int(sel_mask.sum())}"
    if not sel_mask.any():
        sel_mask = np.ones(len(df), dtype=bool)

    sel_df = df[sel_mask]
    y_sel = sel_df["label_a"].to_numpy(dtype=np.int64)
    s_sel = sel_df["score"].to_numpy(dtype=np.float64)

    # Frozen threshold: EXCLUSIVELY from the threshold-selection population.
    thr_info = select_threshold_on_validation(
        y_sel, s_sel, split="validation", criterion=threshold_criterion
    )
    frozen_threshold = float(thr_info["threshold"])

    metric_groups: Dict[str, Any] = {
        FULL_POPULATION: _population_records(df, FULL_POPULATION, frozen_threshold),
        sel_partition: _population_records(sel_df, sel_partition, frozen_threshold),
    }
    # When selection == full population, keep one group only (dict key already
    # identical to FULL_POPULATION).
    all_gen_records: List[Dict[str, Any]] = []
    for group in metric_groups.values():
        all_gen_records.extend(group["per_generator"])

    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "pipeline": pipeline,
        "split": "validation",
        "seed": int(seed),
        "prediction_table": {
            "num_samples": int(len(df)),
            "sample_id_hash": _sample_id_hash(full_ids),
        },
        "frozen_threshold": frozen_threshold,
        "threshold_selection": {
            **thr_info,
            "partition": sel_partition,
            "num_samples": int(sel_mask.sum()),
            "sample_id_hash": _sample_id_hash(sel_df["sample_idx"].to_numpy()),
            "sample_ids": sorted(int(s) for s in sel_df["sample_idx"].to_numpy())
            if sel_partition != FULL_POPULATION
            else None,
            "selection_population_only": True,
        },
        "threshold_selection_partition": sel_partition,
        "metric_groups": metric_groups,
        # Backward-compatible aliases (existing consumers read these keys):
        # `metrics` and `per_generator` from the threshold-selection population,
        # matching the convention that threshold-dependent numbers belong to the
        # partition the threshold was frozen on.
        "metrics": metric_groups[sel_partition]["metrics"],
        "per_generator": all_gen_records,
    }
    if extra:
        for key, value in extra.items():
            if key in results and key in ("frozen_threshold", "metrics", "metric_groups"):
                raise ValueError(f"extra must not override protected key '{key}'.")
            results[key] = value
    return results


def verify_results_consistent(
    results: Dict[str, Any], pred_df: pd.DataFrame, tolerance: float = 0.0
) -> List[str]:
    """Re-derive every metric group from the canonical table; return a list of mismatches."""
    problems: List[str] = []
    df = _normalize_pred_df(pred_df)
    thr_sel = results["threshold_selection"]
    stored_ids = thr_sel.get("sample_ids")
    if stored_ids:
        sel_set = {int(s) for s in stored_ids}
    else:
        sel_set = {int(s) for s in df["sample_idx"]}

    sel_mask = np.array([int(s) in sel_set for s in df["sample_idx"].to_numpy(dtype=np.int64)])
    if not sel_mask.any():
        problems.append("threshold-selection population is empty")
        return problems

    # 1. Frozen threshold must reproduce from the selection population alone.
    recomputed_thr = select_threshold_on_validation(
        df[sel_mask]["label_a"].to_numpy(dtype=np.int64),
        df[sel_mask]["score"].to_numpy(dtype=np.float64),
        split="validation",
        criterion=thr_sel["criterion"],
    )
    if abs(float(recomputed_thr["threshold"]) - float(results["frozen_threshold"])) > tolerance:
        problems.append(
            f"frozen_threshold {results['frozen_threshold']} != selection-population threshold "
            f"{recomputed_thr['threshold']}"
        )

    # 2. Every metric group must reproduce from its own population.
    for name, group in results["metric_groups"].items():
        if name == FULL_POPULATION:
            pop = df
        elif name == results["threshold_selection_partition"]:
            pop = df[sel_mask]
        else:
            problems.append(f"unknown metric group '{name}'")
            continue
        m = compute_binary_metrics(
            pop["label_a"].to_numpy(dtype=np.int64),
            pop["score"].to_numpy(dtype=np.float64),
            threshold=float(results["frozen_threshold"]),
        )
        for key in ("roc_auc", "pr_auc", "f1_score", "accuracy", "balanced_accuracy"):
            if abs(float(m[key]) - float(group["metrics"][key])) > 1e-12:
                problems.append(f"{name}.metrics.{key} does not reproduce from its population")
        if int(group["num_samples"]) != int(len(pop)):
            problems.append(
                f"{name}.num_samples={group['num_samples']} but population has {len(pop)} rows"
            )
        for rec in group["per_generator"]:
            if rec.get("evaluation_population") != name:
                problems.append(
                    f"per-generator record {rec.get('generator_name')} not tagged with population '{name}'"
                )
    return problems