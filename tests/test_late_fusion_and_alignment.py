"""Verification tests for the Aligned Experiment Matrices & 3-Pipeline Late Fusion."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.evaluation.comparison import compare_experiments
from src.evaluation.report import generate_fusion_markdown_report
from src.experiments.registry import build_default_registry
from src.fusion.evaluation import (
    compute_complementarity_analysis,
    run_late_fusion_from_aligned_dfs,
)
from src.fusion.late_fusion import (
    UnifiedLateFusionEnsemble,
    get_fusion_validation_partitions,
)
from src.fusion.predictors import (
    align_pipeline_predictions,
    standardize_ae_scores_dataframe,
)


def _make_synthetic_predictions(
    n: int = 120, split: str = "validation", seed: int = 42, offset: float = 0.0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.array([0] * (n // 4) + [1] * (n - n // 4), dtype=int)
    scores = np.where(labels == 1, 0.7 + offset, 0.3 - offset) + rng.normal(0.0, 0.12, size=n)
    gens = ["Real" if la == 0 else f"SD{1 + (i % 3)}" for i, la in enumerate(labels)]
    return pd.DataFrame({
        "sample_idx": np.arange(n, dtype=int),
        "image_id": [f"{split}_{i:06d}" for i in range(n)],
        "split": [split] * n,
        "label_a": labels,
        "label_b": [0 if la == 0 else 1 + (i % 3) for i, la in enumerate(labels)],
        "generator_name": gens,
        "raw_score": scores,
    })


class TestLateFusionAndAlignment(unittest.TestCase):
    def test_01_registry_alignment_forensics_branches_and_no_forced_resolution(self) -> None:
        reg = build_default_registry()
        self.assertEqual(len(reg.filter(group="forensic_resolutions")), 0)
        branches = reg.filter(group="forensic_branches")
        # Phase 2: 8 canonical branch representations x 2 PCA-study families
        self.assertEqual(len(branches), 16)
        rep_sets = {tuple(cfg.feature_representation["branches"]) for cfg in branches}
        self.assertEqual(len(rep_sets), 8)
        for cfg in branches:
            self.assertEqual(cfg.resolution, 256)
            self.assertEqual(cfg.pipeline, "forensic")

    def test_02_validation_three_way_partition_sizes(self) -> None:
        parts = get_fusion_validation_partitions(seed=42)
        self.assertEqual(len(parts["ae_val"]), 3600)
        self.assertEqual(len(parts["fusion_cal"]), 2700)
        self.assertEqual(len(parts["threshold_sel"]), 2700)
        s_ae = set(parts["ae_val"])
        s_cal = set(parts["fusion_cal"])
        s_thr = set(parts["threshold_sel"])
        self.assertTrue(s_ae.isdisjoint(s_cal))
        self.assertTrue(s_ae.isdisjoint(s_thr))
        self.assertTrue(s_cal.isdisjoint(s_thr))

    def test_03_prediction_alignment_and_ae_standardization(self) -> None:
        f_df = _make_synthetic_predictions(60, "validation", seed=1)
        r_df = _make_synthetic_predictions(60, "validation", seed=2)
        a_raw = _make_synthetic_predictions(60, "validation", seed=3).rename(
            columns={"raw_score": "score_hybrid"}
        )
        a_df = standardize_ae_scores_dataframe(a_raw, score_col="score_hybrid")
        aligned = align_pipeline_predictions(f_df, r_df, a_df)
        self.assertEqual(len(aligned), 60)
        self.assertListEqual(
            list(aligned.columns),
            [
                "sample_idx",
                "image_id",
                "split",
                "label_a",
                "label_b",
                "generator_name",
                "score_forensic",
                "score_rgb",
                "score_ae",
            ],
        )

        # Mismatched label_a must raise ValueError
        bad_r = r_df.copy()
        bad_r.loc[0, "label_a"] = 1 - bad_r.loc[0, "label_a"]
        with self.assertRaises(ValueError):
            align_pipeline_predictions(f_df, bad_r, a_df)

    def test_04_late_fusion_methods_calibration_and_test_isolation(self) -> None:
        cal_df = align_pipeline_predictions(
            _make_synthetic_predictions(120, "validation", seed=10),
            _make_synthetic_predictions(120, "validation", seed=11),
            _make_synthetic_predictions(120, "validation", seed=12),
        )
        thr_df = align_pipeline_predictions(
            _make_synthetic_predictions(120, "validation", seed=20),
            _make_synthetic_predictions(120, "validation", seed=21),
            _make_synthetic_predictions(120, "validation", seed=22),
        )
        test_df = align_pipeline_predictions(
            _make_synthetic_predictions(120, "test", seed=30),
            _make_synthetic_predictions(120, "test", seed=31),
            _make_synthetic_predictions(120, "test", seed=32),
        )

        # Fitting on test_df must raise ValueError
        ens_bad = UnifiedLateFusionEnsemble("learned_weighted", "platt")
        with self.assertRaises(ValueError):
            ens_bad.fit(test_df)

        with tempfile.TemporaryDirectory() as tmp:
            res = run_late_fusion_from_aligned_dfs(
                cal_df=cal_df,
                thr_df=thr_df,
                test_df=test_df,
                output_dir=tmp,
                calibration_method="platt",
            )
            self.assertTrue(os.path.isfile(os.path.join(tmp, "fusion_validation_results.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "fusion_test_results.json")))

            # Check learned weights sum to 1 and are non-negative
            lw_meta = res["validation"]["fusion_models"]["learned_weighted"]["combiner_params"]["weights"]
            self.assertAlmostEqual(
                lw_meta["forensic"] + lw_meta["rgb"] + lw_meta["ae"], 1.0, places=5
            )
            self.assertGreaterEqual(lw_meta["forensic"], 0.0)
            self.assertGreaterEqual(lw_meta["rgb"], 0.0)
            self.assertGreaterEqual(lw_meta["ae"], 0.0)

            # Save/load ensemble parity
            loaded = UnifiedLateFusionEnsemble.load(os.path.join(tmp, "fusion_learned_weighted.pkl"))
            orig = UnifiedLateFusionEnsemble("learned_weighted", "platt").fit(cal_df)
            np.testing.assert_allclose(loaded.predict_proba(test_df), orig.predict_proba(test_df), atol=1e-6)

            # Complementarity & report generation
            comp = res["test"]["complementarity"]
            self.assertEqual(comp["num_samples"], 120)
            self.assertIn("forensic_vs_rgb", comp["pairwise"])
            self.assertIn("unique_false_positives", comp)
            self.assertIn("missed_by_all_three", comp)

            rep_path = generate_fusion_markdown_report(
                os.path.join(tmp, "fusion_test_results.json"),
                out_path=os.path.join(tmp, "fusion_report.md"),
            )
            self.assertTrue(os.path.isfile(rep_path))

    def test_05_complementarity_exact_counts(self) -> None:
        df = pd.DataFrame({
            "sample_idx": [0, 1, 2, 3],
            "image_id": ["v_0", "v_1", "v_2", "v_3"],
            "split": ["validation"] * 4,
            "label_a": [0, 1, 1, 1],
            "label_b": [0, 1, 2, 3],
            "generator_name": ["Real", "SD2.1", "SDXL", "SD3"],
            # 0: forensic FP only; 1: all correct; 2: only AE correct; 3: missed by all 3
            "score_forensic": [0.9, 0.9, 0.1, 0.1],
            "score_rgb": [0.1, 0.9, 0.1, 0.1],
            "score_ae": [0.1, 0.9, 0.9, 0.1],
        })
        comp = compute_complementarity_analysis(df, {"forensic": 0.5, "rgb": 0.5, "ae": 0.5})
        self.assertEqual(comp["unique_false_positives"]["forensic"], 1)
        self.assertEqual(comp["unique_false_positives"]["rgb"], 0)
        self.assertEqual(comp["correctly_detected_by_only_one"]["ae"], 1)
        self.assertEqual(comp["correct_by_all_three"], 1)
        self.assertEqual(comp["missed_by_all_three"], 1)


if __name__ == "__main__":
    unittest.main()
