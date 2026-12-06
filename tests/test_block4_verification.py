"""Block 4 Evaluation, 3-Way Validation Coverage & Late-Fusion Verification Tests."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.ae.dataset import AEDictAdapter
from src.ae.evaluation import compute_class_error_stats
from src.data.split_dataset import SplitImageDataset
from src.evaluation.analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from src.evaluation.comparison import compare_experiments
from src.evaluation.metrics import compute_binary_metrics, select_threshold_on_validation
from src.evaluation.report import generate_fusion_markdown_report, generate_markdown_report
from src.fusion.evaluation import run_late_fusion_from_aligned_dfs
from src.fusion.late_fusion import get_fusion_validation_partitions
from src.fusion.predictors import align_pipeline_predictions
from src.rgb.split_dataset import RGBSplitDataset


def _synth_preds(sample_idxs, y_true, scores, split="validation"):
    gens = ["Real" if y == 0 else ("SD2.1" if i % 2 == 0 else "SDXL") for i, y in enumerate(y_true)]
    lbs = [0 if y == 0 else (1 if i % 2 == 0 else 2) for i, y in enumerate(y_true)]
    return pd.DataFrame(
        {
            "sample_idx": sample_idxs,
            "image_id": [f"{split}_{int(s):06d}" for s in sample_idxs],
            "split": [split] * len(sample_idxs),
            "label_a": y_true,
            "label_b": lbs,
            "generator_name": gens,
            "raw_score": scores,
        }
    )


class TestBlock4Verification(unittest.TestCase):
    """Covers validation partition coverage, Block 4 metrics/plots/reports, and fusion integrity."""

    def test_01_three_way_validation_partition_coverage_and_identity_match(self) -> None:
        parts = get_fusion_validation_partitions(seed=42)
        ae_val = set(parts["ae_val"])
        cal = set(parts["fusion_cal"])
        thr = set(parts["threshold_sel"])

        self.assertEqual(len(ae_val), 3600)
        self.assertEqual(len(cal), 2700)
        self.assertEqual(len(thr), 2700)
        self.assertTrue(ae_val.isdisjoint(cal))
        self.assertTrue(ae_val.isdisjoint(thr))
        self.assertTrue(cal.isdisjoint(thr))
        self.assertEqual(len(ae_val | cal | thr), 9000)

        # Verify identical sample identities across SplitImageDataset, RGBSplitDataset, AEDictAdapter
        ds_base = SplitImageDataset(split="validation", resolution=256)
        ds_rgb = RGBSplitDataset(split="validation", mode="A", resolution=256)
        ds_ae = AEDictAdapter(split="validation", class_filter=None)

        self.assertEqual(len(ds_base), 9000)
        self.assertEqual(len(ds_rgb), 9000)
        self.assertEqual(len(ds_ae), 9000)
        self.assertEqual(ds_base.sample_idxs, [r["sample_idx"] for r in ds_rgb.get_metadata_records()])
        self.assertEqual(ds_base.sample_idxs, [e.sample_idx for e in ds_ae._all_entries])

    def test_02_metrics_positive_class_threshold_and_per_generator(self) -> None:
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.8, 0.9, 0.95], dtype=np.float64)

        thr_info = select_threshold_on_validation(y_true, scores, split="validation")
        thr = thr_info["threshold"]
        self.assertGreater(thr, 0.4)
        self.assertLess(thr, 0.7)

        # Reject threshold selection on test split
        with self.assertRaises(ValueError):
            select_threshold_on_validation(y_true, scores, split="test")

        m = compute_binary_metrics(y_true, scores, threshold=thr)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["balanced_accuracy"], 1.0)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["f1_score"], 1.0)
        self.assertAlmostEqual(m["roc_auc"], 1.0)
        self.assertAlmostEqual(m["pr_auc"], 1.0)
        self.assertEqual(m["confusion_matrix"]["matrix"], [[4, 0], [0, 4]])

        df = _synth_preds(list(range(8)), y_true, scores).rename(columns={"raw_score": "score"})
        gen_recs = analyze_by_generator(df, thr)
        self.assertEqual({g["generator_name"] for g in gen_recs}, {"Real", "SD2.1", "SDXL"})
        r_vs_a = analyze_real_vs_ai(df, thr)
        self.assertEqual(r_vs_a["real"]["count"], 4)
        self.assertEqual(r_vs_a["ai"]["count"], 4)
        errs = analyze_errors(df, thr)
        self.assertEqual(errs["false_positive_count"], 0)
        self.assertEqual(errs["false_negative_count"], 0)

    def test_03_alignment_rejects_mismatches_and_duplicates(self) -> None:
        idxs = list(range(10))
        y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 1], dtype=np.int64)
        s = np.linspace(0.1, 0.9, 10)
        f_df = _synth_preds(idxs, y, s)
        r_df = _synth_preds(idxs, y, s)
        a_df = _synth_preds(idxs, y, s)

        aligned = align_pipeline_predictions(f_df, r_df, a_df)
        self.assertEqual(len(aligned), 10)

        # Label mismatch must fail
        bad_r = r_df.copy()
        bad_r.loc[0, "label_a"] = 1 - bad_r.loc[0, "label_a"]
        with self.assertRaises(ValueError):
            align_pipeline_predictions(f_df, bad_r, a_df)

        # Split mismatch must fail
        bad_a = a_df.copy()
        bad_a.loc[0, "split"] = "test"
        with self.assertRaises(ValueError):
            align_pipeline_predictions(f_df, r_df, bad_a)

    def test_04_ae_reconstruction_error_stats_and_late_fusion_reports(self) -> None:
        rng = np.random.default_rng(42)
        cal_idxs = list(range(0, 40))
        thr_idxs = list(range(40, 80))
        y_cal = np.array([0] * 10 + [1] * 30, dtype=np.int64)
        y_thr = np.array([0] * 10 + [1] * 30, dtype=np.int64)

        def _scores(y):
            return np.where(y == 0, rng.uniform(0.05, 0.35, len(y)), rng.uniform(0.65, 0.95, len(y)))

        cal_df = align_pipeline_predictions(
            _synth_preds(cal_idxs, y_cal, _scores(y_cal)),
            _synth_preds(cal_idxs, y_cal, _scores(y_cal)),
            _synth_preds(cal_idxs, y_cal, _scores(y_cal)),
        )
        thr_df = align_pipeline_predictions(
            _synth_preds(thr_idxs, y_thr, _scores(y_thr)),
            _synth_preds(thr_idxs, y_thr, _scores(y_thr)),
            _synth_preds(thr_idxs, y_thr, _scores(y_thr)),
        )

        # AE reconstruction error summary stats
        ae_df = pd.DataFrame({
            "label_a": y_thr,
            "error_pixel_real": rng.uniform(0.01, 0.05, len(y_thr)),
            "error_pixel_ai": rng.uniform(0.01, 0.05, len(y_thr)),
            "score_hybrid": thr_df["score_ae"].to_numpy(),
        })
        err_stats = compute_class_error_stats(ae_df)
        self.assertIn("real", err_stats)
        self.assertIn("ai", err_stats)
        self.assertIn("error_pixel_real", err_stats["real"])

        with tempfile.TemporaryDirectory() as tmp:
            res = run_late_fusion_from_aligned_dfs(
                cal_df=cal_df,
                thr_df=thr_df,
                test_df=None,
                output_dir=tmp,
                calibration_method="platt",
                threshold_criterion="balanced_accuracy",
                seed=42,
            )
            self.assertIn("validation", res)
            sys_names = set(res["validation"]["systems"].keys())
            self.assertEqual(
                sys_names,
                {"forensic", "rgb", "ae", "equal_weight", "learned_weighted", "logistic_stacking"},
            )
            fusion_json = os.path.join(tmp, "fusion_validation_results.json")
            self.assertTrue(os.path.isfile(fusion_json))
            md_path = generate_fusion_markdown_report(fusion_json, out_path=os.path.join(tmp, "fusion_report.md"))
            self.assertTrue(os.path.isfile(md_path))


if __name__ == "__main__":
    unittest.main()
