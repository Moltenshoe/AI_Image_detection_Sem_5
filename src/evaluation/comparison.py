"""Phase 6 — Consolidated Experiment Comparison (CSV & JSON)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .visualizations import plot_experiment_comparison


def _load_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _extract_ae_v2_metrics(exp_dir: str, split: str) -> Optional[Dict[str, Any]]:
    """Read existing AE v2 summary JSONs if present so AE v2 can be compared cleanly."""
    candidates = [
        os.path.join(exp_dir, f"{split}_metrics.json"),
        os.path.join(exp_dir, "ablation_summary.json"),
        os.path.join(exp_dir, "eval_summary.json"),
    ]
    for p in candidates:
        data = _load_json_if_exists(p)
        if data is not None:
            return data
    return None


def compare_experiments(
    experiment_dirs: Sequence[str],
    out_dir: str = "outputs/comparison",
    pipeline_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Consolidate experiment configs, validation/test metrics, and efficiency into CSV + JSON.

    Explicitly records `validation_protocol` and `feature_representation` and warns
    when compared experiments span different validation protocols or feature inputs.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    protocols_seen = set()
    feature_reps_seen = set()

    for exp_dir in experiment_dirs:
        cfg_path = os.path.join(exp_dir, "config.json")
        if not os.path.isfile(cfg_path):
            continue
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if pipeline_filter is not None and cfg.get("pipeline") not in pipeline_filter:
            continue

        val_res = _load_json_if_exists(os.path.join(exp_dir, "validation_results.json"))
        test_res = _load_json_if_exists(os.path.join(exp_dir, "test_results.json"))

        if val_res is None and cfg.get("pipeline") in ("ae", "hybrid"):
            val_res = _extract_ae_v2_metrics(exp_dir, "validation")
        if test_res is None and cfg.get("pipeline") in ("ae", "hybrid"):
            test_res = _extract_ae_v2_metrics(exp_dir, "test")

        val_m = (val_res or {}).get("metrics", {})
        test_m = (test_res or {}).get("metrics", {})
        eff = (test_res or val_res or {}).get("efficiency", {})

        proto = cfg.get("validation_protocol", "unknown")
        frep = json.dumps(cfg.get("feature_representation", {}), sort_keys=True)
        protocols_seen.add(proto)
        feature_reps_seen.add(frep)

        rows.append({
            "experiment_id": cfg.get("experiment_id"),
            "pipeline": cfg.get("pipeline"),
            "validation_protocol": proto,
            "resolution": cfg.get("resolution"),
            "train_fraction": cfg.get("train_fraction"),
            "feature_representation": frep,
            "feature_count": (val_res or test_res or {}).get("feature_count"),
            "model_architecture": cfg.get("model_architecture"),
            "model_variant": cfg.get("model_variant"),
            "val_accuracy": val_m.get("accuracy"),
            "val_balanced_accuracy": val_m.get("balanced_accuracy"),
            "val_f1_score": val_m.get("f1_score"),
            "val_roc_auc": val_m.get("roc_auc"),
            "val_pr_auc": val_m.get("pr_auc"),
            "test_accuracy": test_m.get("accuracy"),
            "test_balanced_accuracy": test_m.get("balanced_accuracy"),
            "test_f1_score": test_m.get("f1_score"),
            "test_roc_auc": test_m.get("roc_auc"),
            "test_pr_auc": test_m.get("pr_auc"),
            "params_total": eff.get("params_total"),
            "checkpoint_size_mb": eff.get("checkpoint_size_mb"),
            "inference_ms_per_img": eff.get("inference_ms_per_img"),
            "throughput_img_per_sec": eff.get("throughput_img_per_sec"),
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "comparison.csv")
    json_path = os.path.join(out_dir, "comparison.json")
    df.to_csv(csv_path, index=False)

    notes: List[str] = []
    if len(protocols_seen) > 1:
        notes.append(
            f"Experiments use distinct validation protocols ({sorted(protocols_seen)}); "
            "do not treat validation metrics across protocols as directly equivalent."
        )
    if len(feature_reps_seen) > 1:
        notes.append(
            "Experiments use different feature representations / input modalities; "
            "interpret comparisons alongside feature_representation."
        )

    plot_path = plot_experiment_comparison(
        df, os.path.join(out_dir, "comparison_val_roc_auc.png"), metric="val_roc_auc"
    )

    summary = {
        "num_experiments": len(rows),
        "validation_protocols": sorted(protocols_seen),
        "comparability_notes": notes,
        "experiments": rows,
        "csv_path": csv_path,
        "plot_path": plot_path,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
