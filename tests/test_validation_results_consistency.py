"""T-A: P1 consistency tests.

All metrics must derive from ONE canonical prediction table; the frozen
threshold must come exclusively from the threshold-selection population
(identified by exact sample IDs); full-validation and threshold-selection
metrics are separate groups and are NOT required to be equal to each other.
"""

import json
import os
import unittest

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_binary_metrics, select_threshold_on_validation
from src.evaluation.validation_results import (
    FULL_POPULATION,
    build_validation_results,
    verify_results_consistent,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P1_EXP = os.path.join(
    PROJECT_ROOT, "outputs", "experiments", "forensic_lgb_small_b111_r256_f100"
)


def _make_pred_df(n=600, seed=7):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n)
    scores = np.clip(0.35 + 0.3 * labels + rng.normal(0, 0.15, size=n), 0.0, 1.0)
    return pd.DataFrame(
        {
            "sample_idx": np.arange(n, dtype=np.int64),
            "image_id": [f"img_{i:05d}" for i in range(n)],
            "split": ["validation"] * n,
            "label_a": labels.astype(np.int64),
            "label_b": labels.astype(np.int64),
            "generator_name": ["Real" if l == 0 else "SDXL" for l in labels],
            "raw_score": scores.astype(np.float64),
        }
    )


class TestValidationResultsConsistency(unittest.TestCase):
    def setUp(self):
        self.df = _make_pred_df()
        self.sel_ids = [int(s) for s in self.df["sample_idx"][::3]]  # exact ID subset
        self.res = build_validation_results(
            self.df,
            experiment_id="synthetic_test",
            pipeline="forensics",
            seed=42,
            threshold_sel_ids=self.sel_ids,
        )

    def test_selection_population_identified_by_exact_ids(self):
        thr = self.res["threshold_selection"]
        self.assertEqual(sorted(thr["sample_ids"]), sorted(self.sel_ids))
        self.assertEqual(thr["num_samples"], len(self.sel_ids))
        self.assertTrue(thr["selection_population_only"])
        self.assertEqual(self.res["threshold_selection_partition"], f"threshold_sel_{len(self.sel_ids)}")

    def test_frozen_threshold_reproduces_from_selection_only(self):
        sel = self.df[self.df["sample_idx"].isin(self.sel_ids)]
        expected = select_threshold_on_validation(
            sel["label_a"].to_numpy(), sel["raw_score"].to_numpy(),
            split="validation", criterion="balanced_accuracy",
        )
        self.assertEqual(float(expected["threshold"]), float(self.res["frozen_threshold"]))

    def test_full_group_reproduces_from_full_population(self):
        g = self.res["metric_groups"][FULL_POPULATION]
        m = compute_binary_metrics(
            self.df["label_a"].to_numpy(), self.df["raw_score"].to_numpy(),
            threshold=float(self.res["frozen_threshold"]),
        )
        self.assertEqual(g["num_samples"], len(self.df))
        for key in ("roc_auc", "pr_auc", "f1_score", "accuracy", "balanced_accuracy"):
            self.assertEqual(float(m[key]), float(g["metrics"][key]))
        for key in ("tp", "fp", "tn", "fn"):
            self.assertEqual(m["confusion_matrix"][key], g["metrics"]["confusion_matrix"][key])

    def test_selection_group_reproduces_from_selection_population(self):
        sel = self.df[self.df["sample_idx"].isin(self.sel_ids)]
        g = self.res["metric_groups"][self.res["threshold_selection_partition"]]
        m = compute_binary_metrics(
            sel["label_a"].to_numpy(), sel["raw_score"].to_numpy(),
            threshold=float(self.res["frozen_threshold"]),
        )
        self.assertEqual(g["num_samples"], len(sel))
        for key in ("roc_auc", "pr_auc", "f1_score", "accuracy"):
            self.assertEqual(float(m[key]), float(g["metrics"][key]))
        for key in ("tp", "fp", "tn", "fn"):
            self.assertEqual(m["confusion_matrix"][key], g["metrics"]["confusion_matrix"][key])

    def test_groups_are_separate_populations_and_not_forced_equal(self):
        groups = self.res["metric_groups"]
        self.assertIn(FULL_POPULATION, groups)
        sel_name = self.res["threshold_selection_partition"]
        self.assertNotEqual(sel_name, FULL_POPULATION)
        self.assertEqual(groups[FULL_POPULATION]["num_samples"], 600)
        self.assertEqual(groups[sel_name]["num_samples"], 200)

    def test_per_generator_records_identify_population(self):
        sel_name = self.res["threshold_selection_partition"]
        for name, g in self.res["metric_groups"].items():
            self.assertGreater(len(g["per_generator"]), 0)
            for rec in g["per_generator"]:
                self.assertEqual(rec["evaluation_population"], name)
                self.assertEqual(rec["population_num_samples"], g["num_samples"])
            total = sum(rec["count"] for rec in g["per_generator"])
            self.assertEqual(total, g["num_samples"])
        # Both populations appear among the (flattened) backward-compatible list.
        pops = {r["evaluation_population"] for r in self.res["per_generator"]}
        self.assertEqual(pops, {FULL_POPULATION, sel_name})

    def test_backward_compatible_keys(self):
        self.assertIn("frozen_threshold", self.res)
        self.assertIn("metrics", self.res)
        self.assertIn("per_generator", self.res)
        sel_name = self.res["threshold_selection_partition"]
        self.assertEqual(self.res["metrics"], self.res["metric_groups"][sel_name]["metrics"])

    def test_verify_reports_no_problems(self):
        self.assertEqual(verify_results_consistent(self.res, self.df), [])

    def test_verify_detects_tampered_threshold(self):
        bad = json.loads(json.dumps(self.res))
        bad["frozen_threshold"] = float(bad["frozen_threshold"]) + 0.1
        problems = verify_results_consistent(bad, self.df)
        self.assertTrue(any("frozen_threshold" in p for p in problems))

    def test_verify_detects_wrong_population_metrics(self):
        bad = json.loads(json.dumps(self.res))
        sel_name = bad["threshold_selection_partition"]
        bad["metric_groups"][sel_name]["metrics"]["roc_auc"] = 0.999
        problems = verify_results_consistent(bad, self.df)
        self.assertTrue(any("roc_auc" in p for p in problems))

    def test_no_selection_ids_means_full_population(self):
        res = build_validation_results(
            self.df, experiment_id="synthetic_test", pipeline="forensics", seed=42
        )
        self.assertEqual(res["metric_groups"][FULL_POPULATION]["num_samples"], 600)
        self.assertIsNone(res["threshold_selection"]["sample_ids"])
        self.assertEqual(verify_results_consistent(res, self.df), [])

    def test_duplicate_sample_ids_rejected(self):
        bad = pd.concat([self.df, self.df.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            build_validation_results(bad, experiment_id="x", pipeline="forensics")


class TestRealArtifactRegression(unittest.TestCase):
    """Run against the actual lgb_small prediction parquet (read-only)."""

    def test_lgb_small_artifact_reproduces_consistently(self):
        parquet = os.path.join(P1_EXP, "validation_predictions.parquet")
        if not os.path.isfile(parquet):
            self.skipTest("artifact not available")
        from src.fusion.late_fusion import get_fusion_validation_partitions

        df = pd.read_parquet(parquet)
        thr_ids = get_fusion_validation_partitions(seed=42)["threshold_sel"]
        res = build_validation_results(
            df,
            experiment_id="forensic_lgb_small_b111_r256_f100",
            pipeline="forensics",
            seed=42,
            threshold_sel_ids=thr_ids,
        )
        self.assertEqual(res["threshold_selection"]["num_samples"], 2700)
        self.assertEqual(res["metric_groups"][FULL_POPULATION]["num_samples"], len(df))
        self.assertEqual(verify_results_consistent(res, df), [])

        # The confusion matrix at the frozen threshold must be derivable from the
        # parquet itself (P1's original contradiction: JSON tp=497 with max
        # raw_score 0.8405 at threshold 0.8539 => tp must be 0).
        thr = float(res["frozen_threshold"])
        sel = df[df["sample_idx"].isin(set(int(s) for s in thr_ids))]
        y = sel["label_a"].to_numpy()
        s = sel["raw_score"].to_numpy()
        tp = int(((y == 1) & (s >= thr)).sum())
        self.assertEqual(
            tp,
            int(
                res["metric_groups"][res["threshold_selection_partition"]]["metrics"]
                ["confusion_matrix"]["tp"]
            ),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)