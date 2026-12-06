"""Phase 5/6 — CLI Entry Point for Block 4 Evaluation, Comparison & Reporting."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import List

from .comparison import compare_experiments
from .evaluator import ModelEvaluator
from .report import generate_fusion_markdown_report, generate_markdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Block 4 Evaluation & Comparison CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_p = subparsers.add_parser("evaluate", help="Evaluate a trained experiment.")
    eval_p.add_argument("--experiment-dir", type=str, required=True)
    eval_p.add_argument("--split", type=str, choices=["validation", "test"], required=True)
    eval_p.add_argument("--checkpoint-name", type=str, default="best_checkpoint.pt")
    eval_p.add_argument("--threshold-criterion", type=str, default="balanced_accuracy")
    eval_p.add_argument("--frozen-threshold", type=float, default=None)
    eval_p.add_argument("--max-samples", type=int, default=None)
    eval_p.add_argument("--num-workers", type=int, default=0)
    eval_p.add_argument("--robustness", action="store_true")
    eval_p.add_argument("--robustness-max-samples", type=int, default=200)

    comp_p = subparsers.add_parser("compare", help="Compare multiple experiments.")
    comp_p.add_argument("--experiment-dirs", nargs="*", default=None)
    comp_p.add_argument("--experiments-root", type=str, default="outputs/experiments")
    comp_p.add_argument("--out-dir", type=str, default="outputs/comparison")
    comp_p.add_argument("--pipeline", type=str, default=None, choices=["forensic", "rgb", "ae", "hybrid"])
    comp_p.add_argument("--fusion-results", type=str, default=None, help="Optional path to fusion_*_results.json.")

    args = parser.parse_args()

    if args.command == "evaluate":
        evaluator = ModelEvaluator(
            experiment_dir=args.experiment_dir,
            checkpoint_name=args.checkpoint_name,
        )
        if args.split == "validation":
            res = evaluator.evaluate_validation(
                threshold_criterion=args.threshold_criterion,
                max_samples=args.max_samples,
                num_workers=args.num_workers,
                run_robustness=args.robustness,
                robustness_max_samples=args.robustness_max_samples,
            )
        else:
            res = evaluator.evaluate_test(
                frozen_threshold=args.frozen_threshold,
                max_samples=args.max_samples,
                num_workers=args.num_workers,
                run_robustness=args.robustness,
                robustness_max_samples=args.robustness_max_samples,
            )
        print(json.dumps(res["metrics"], indent=2))
        return

    if args.command == "compare":
        dirs: List[str] = list(args.experiment_dirs or [])
        if not dirs:
            dirs = sorted(
                d for d in glob.glob(os.path.join(args.experiments_root, "*")) if os.path.isdir(d)
            )
        pf = [args.pipeline] if args.pipeline else None
        summary = compare_experiments(dirs, out_dir=args.out_dir, pipeline_filter=pf)
        report_name = f"{args.pipeline}_report.md" if args.pipeline else "report.md"
        report_path = generate_markdown_report(
            summary, out_path=os.path.join(args.out_dir, report_name)
        )
        summary["report_path"] = report_path
        if args.fusion_results:
            summary["fusion_report_path"] = generate_fusion_markdown_report(
                args.fusion_results, out_path=os.path.join(args.out_dir, "fusion_report.md")
            )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
