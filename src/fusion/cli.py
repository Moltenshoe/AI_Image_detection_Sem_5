"""CLI Entry Point for Unified Three-Pipeline Late-Fusion Evaluation."""

from __future__ import annotations

import argparse
import json

from .evaluation import run_late_fusion_from_aligned_dfs
from .late_fusion import get_fusion_validation_partitions
from .predictors import align_pipeline_predictions, predict_ae_bundle, predict_forensic_or_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-pipeline late-fusion calibration and evaluation.")
    parser.add_argument("--forensic-dir", type=str, required=True, help="Trained Forensics experiment dir.")
    parser.add_argument("--rgb-dir", type=str, required=True, help="Trained RGB experiment dir.")
    parser.add_argument("--ae-bundle", type=str, required=True, help="Path to AE hybrid_detector_bundle.pt.")
    parser.add_argument("--output-dir", type=str, default="outputs/fusion")
    parser.add_argument("--calibration", type=str, default="platt", choices=["platt", "minmax", "none"])
    parser.add_argument("--threshold-criterion", type=str, default="balanced_accuracy")
    parser.add_argument("--evaluate-test", action="store_true", help="Also run frozen-threshold test evaluation.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    parts = get_fusion_validation_partitions(seed=args.seed)

    f_cal = predict_forensic_or_rgb(args.forensic_dir, "validation", allowed_sample_idxs=parts["fusion_cal"])
    r_cal = predict_forensic_or_rgb(args.rgb_dir, "validation", allowed_sample_idxs=parts["fusion_cal"])
    a_cal = predict_ae_bundle(args.ae_bundle, "validation", allowed_sample_idxs=parts["fusion_cal"])
    cal_df = align_pipeline_predictions(f_cal, r_cal, a_cal)

    f_thr = predict_forensic_or_rgb(args.forensic_dir, "validation", allowed_sample_idxs=parts["threshold_sel"])
    r_thr = predict_forensic_or_rgb(args.rgb_dir, "validation", allowed_sample_idxs=parts["threshold_sel"])
    a_thr = predict_ae_bundle(args.ae_bundle, "validation", allowed_sample_idxs=parts["threshold_sel"])
    thr_df = align_pipeline_predictions(f_thr, r_thr, a_thr)

    test_df = None
    if args.evaluate_test:
        f_te = predict_forensic_or_rgb(args.forensic_dir, "test")
        r_te = predict_forensic_or_rgb(args.rgb_dir, "test")
        a_te = predict_ae_bundle(args.ae_bundle, "test")
        test_df = align_pipeline_predictions(f_te, r_te, a_te)

    res = run_late_fusion_from_aligned_dfs(
        cal_df=cal_df,
        thr_df=thr_df,
        test_df=test_df,
        output_dir=args.output_dir,
        calibration_method=args.calibration,
        threshold_criterion=args.threshold_criterion,
        seed=args.seed,
    )
    print(json.dumps({k: v["systems"] for k, v in res.items()}, indent=2, default=str))


if __name__ == "__main__":
    main()
