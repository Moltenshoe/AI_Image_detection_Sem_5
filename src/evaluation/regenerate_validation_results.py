"""Regenerate SELF-CONSISTENT validation results from canonical prediction tables.

Reads each experiment's `validation_predictions.parquet` (the canonical,
non-leaking prediction table) and rebuilds `validation_results_v2.json` in a
SEPARATE output directory (`outputs/reconciled/` by default). Existing
experiment artifacts are never modified or deleted.

Every regenerated artifact is verified before it is trusted: every metric group
must reproduce exactly from its own evaluation population, and the frozen
threshold must reproduce from the threshold-selection population alone.

Usage:
    .venv/bin/python -m src.evaluation.regenerate_validation_results --all
    .venv/bin/python -m src.evaluation.regenerate_validation_results \\
        --experiment-dir outputs/experiments/forensic_lgb_small_b111_r256_f100
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from src.evaluation.validation_results import build_validation_results, verify_results_consistent


def _read_predictions(exp_dir: str) -> Optional[pd.DataFrame]:
    for name in ("validation_predictions.parquet", "validation_predictions.parquet.gz"):
        path = os.path.join(exp_dir, name)
        if os.path.isfile(path):
            return pd.read_parquet(path)
    return None


def _experiment_seed(exp_dir: str) -> int:
    for name in ("results.json", "experiment.json"):
        path = os.path.join(exp_dir, name)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return int(data.get("seed", 42))
            except (OSError, ValueError, TypeError):
                pass
    return 42


def regenerate_experiment(exp_dir: str, out_root: str) -> Dict[str, Any]:
    exp_id = os.path.basename(os.path.normpath(exp_dir))
    report: Dict[str, Any] = {"experiment_id": exp_id, "source": exp_dir, "status": "unknown"}

    pred_df = _read_predictions(exp_dir)
    if pred_df is None:
        report["status"] = "skipped_no_predictions"
        return report

    seed = _experiment_seed(exp_dir)
    threshold_sel_ids: Optional[List[int]] = None
    if len(pred_df) == 9000:
        from src.fusion.late_fusion import get_fusion_validation_partitions

        threshold_sel_ids = get_fusion_validation_partitions(seed=seed)["threshold_sel"]

    pipeline = "forensics" if exp_id.startswith("forensic_") else "rgb"
    results = build_validation_results(
        pred_df,
        experiment_id=exp_id,
        pipeline=pipeline,
        seed=seed,
        threshold_sel_ids=threshold_sel_ids,
    )
    problems = verify_results_consistent(results, pred_df)
    report["verification_problems"] = problems
    report["status"] = "verified" if not problems else "FAILED_VERIFICATION"
    report["frozen_threshold"] = results["frozen_threshold"]
    report["threshold_selection_partition"] = results["threshold_selection_partition"]
    report["metric_groups"] = {
        name: {
            "partition": g["partition"],
            "num_samples": g["num_samples"],
            "metrics": g["metrics"],
        }
        for name, g in results["metric_groups"].items()
    }

    # Provenance: comparison against the pre-existing (possibly inconsistent) artifact.
    old_path = os.path.join(exp_dir, "validation_results.json")
    if os.path.isfile(old_path):
        with open(old_path, "r", encoding="utf-8") as f:
            old = json.load(f)
        report["old_artifact_comparison"] = {
            "old_frozen_threshold": old.get("frozen_threshold"),
            "old_metrics_key": old.get("metrics", {}).get("roc_auc"),
            "old_num_samples_reported": old.get("metrics", {}).get("num_samples"),
        }

    out_dir = os.path.join(out_root, exp_id)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "validation_results_v2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    report["output"] = out_path
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", action="append", default=None)
    parser.add_argument("--all", action="store_true", help="all experiments with validation predictions")
    parser.add_argument("--out-root", default="outputs/reconciled")
    args = parser.parse_args()

    exp_dirs: List[str] = list(args.experiment_dir or [])
    if args.all or not exp_dirs:
        root = "outputs/experiments"
        exp_dirs = [
            os.path.join(root, d)
            for d in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, d))
        ]

    reports = []
    for exp_dir in exp_dirs:
        if not os.path.isdir(exp_dir):
            print(f"[skip] not a directory: {exp_dir}")
            continue
        rep = regenerate_experiment(exp_dir, args.out_root)
        reports.append(rep)
        print(f"[{rep['status']}] {rep['experiment_id']}")

    summary_path = os.path.join(args.out_root, "reconciliation_report.json")
    os.makedirs(args.out_root, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    n_ok = sum(1 for r in reports if r["status"] == "verified")
    print(f"\n{n_ok}/{len(reports)} verified; report -> {summary_path}")


if __name__ == "__main__":
    main()