"""T-REG: Phase 2 registry redesign.

- LightGBM removed from future experiment generation (historical artifacts
  remain loadable/inspectable).
- 10%/25% forensic data-fraction experiments removed; no f100 duplicates.
- PCA matrix: valid component counts, non-PCA baselines preserved.
- RGB / AE matrices untouched.
"""

import json
import os
import unittest

from src.experiments.registry import ExperimentRegistry, build_default_registry

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HISTORICAL_LGB_EXP = os.path.join(
    PROJECT_ROOT, "outputs", "experiments", "forensic_lgb_small_b111_r256_f100"
)

PCA_EXPECTED_DIMS = {
    "branch_A": 34,
    "branch_B": 30,
    "branch_C_LBP": 16,
    "branch_D_MFR": 5,
    "branch_E": 26,
    "branch_AB": 64,
    "branch_ABE": 90,
    "branch_ABCD": 85,
    "b111": 111,
}


class TestRegistryRedesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = build_default_registry()
        cls.forensic = cls.reg.filter(pipeline="forensic")

    def test_no_lightgbm_in_future_matrix(self):
        offenders = [
            c.experiment_id for c in self.reg.filter() if c.model_architecture == "lightgbm"
        ]
        self.assertEqual(offenders, [])

    def test_retained_model_families_present(self):
        archs = {c.model_architecture for c in self.forensic}
        self.assertEqual(
            archs, {"xgboost", "catboost", "logistic_regression", "tiny_mlp"}
        )

    def test_no_10_or_25_percent_forensic_fractions(self):
        bad = [
            c.experiment_id
            for c in self.forensic
            if c.group == "forensic_fractions" and c.train_fraction in (0.1, 0.25)
        ]
        self.assertEqual(bad, [])

    def test_no_duplicate_fraction_vs_budget_at_100(self):
        frac_ids = {c.experiment_id for c in self.forensic if c.group == "forensic_fractions"}
        for c in self.forensic:
            if c.group == "forensic_fractions":
                self.assertNotEqual(c.train_fraction, 1.0)
                self.assertNotIn(c.experiment_id, {
                    x.experiment_id for x in self.forensic if x.group == "forensic_budgets"
                })

    def test_experiment_counts(self):
        groups = {}
        for c in self.forensic:
            groups[c.group] = groups.get(c.group, 0) + 1
        self.assertEqual(groups.get("forensic_budgets"), 15)   # 3 families x 5 budgets
        self.assertEqual(groups.get("forensic_models"), 2)     # tiny_mlp small/large
        self.assertEqual(groups.get("forensic_branches"), 16)  # 8 reps x 2 PCA-study families
        self.assertEqual(groups.get("forensic_pca"), 36)       # 9 reps x 2 k x 2 families
        self.assertEqual(groups.get("forensic_fractions"), 6)  # 3 families x f50/f75
        self.assertEqual(len(self.forensic), 75)

    def test_pca_component_counts_valid_and_nonarbitrary(self):
        pca_cfgs = [c for c in self.forensic if c.group == "forensic_pca"]
        seen = {}
        for c in pca_cfgs:
            rep = c.feature_representation
            self.assertIn("pca", rep)
            k = int(rep["pca"]["n_components"])
            if "budget" in rep:
                dim = 111
                tag = "b111"
            else:
                tag = c.experiment_id.split("_default_")[1].split("_pca")[0]
                dim = PCA_EXPECTED_DIMS[tag]
            self.assertGreaterEqual(k, 2)
            self.assertLess(k, dim, f"{c.experiment_id}: k={k} must be < {dim}")
            seen.setdefault(tag, set()).add(k)
        self.assertEqual(set(seen), set(PCA_EXPECTED_DIMS))
        for tag, ks in seen.items():
            dim = PCA_EXPECTED_DIMS[tag]
            self.assertEqual(ks, {max(2, dim // 2), max(3, (3 * dim) // 4)}, tag)

    def test_non_pca_baselines_preserved(self):
        ids = {c.experiment_id for c in self.forensic}
        # full-111 baselines (existing budget-group experiments, not duplicated)
        self.assertIn("forensic_xgb_default_b111_r256_f100", ids)
        self.assertIn("forensic_logreg_default_b111_r256_f100", ids)
        # branch baselines registered non-PCA for both PCA-study families
        for tag in PCA_EXPECTED_DIMS:
            if tag == "b111":
                continue
            for m in ("xgb", "logreg"):
                cfg = self.reg.get(f"forensic_{m}_default_{tag}_f100")
                self.assertNotIn("pca", cfg.feature_representation)
                self.assertIn("branches", cfg.feature_representation)

    def test_every_pca_rep_has_same_family_baseline(self):
        ids = {c.experiment_id for c in self.forensic}
        for c in self.forensic:
            if c.group != "forensic_pca":
                continue
            prefix = c.experiment_id.split("_pca")[0]  # e.g. forensic_xgb_default_branch_A
            if prefix.endswith("_b111"):
                self.assertIn(f"{prefix}_r256_f100", ids)  # existing budget-group baseline
            else:
                self.assertIn(f"{prefix}_f100", ids)

    def test_rgb_and_ae_matrices_untouched(self):
        # Active RGB matrix: exactly 11 v2 configurations (Lab removed).
        rgb_ids = [c.experiment_id for c in self.reg.filter(pipeline="rgb")]
        self.assertEqual(len(rgb_ids), 11)
        expected_rgb = {
            "rgb_v2_mobilenet_v3_small_rgb_r256_f100",
            "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100",
            "rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100",
            "rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100",
            "rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100",
            "rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100",
            "rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100",
            "rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100",
            "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10",
            "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25",
            "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50",
        }
        self.assertEqual(set(rgb_ids), expected_rgb)
        for c in self.reg.filter(pipeline="rgb"):
            rep = str(c.feature_representation).lower()
            self.assertNotIn("lab", rep)
            self.assertIn(c.feature_representation.get("input"), ("rgb", "rgb_pid"))
        # Five AE/hybrid registrations remain unchanged.
        ae_ids = {
            c.experiment_id
            for c in self.reg.filter(pipeline="ae") + self.reg.filter(pipeline="hybrid")
        }
        self.assertEqual(
            ae_ids,
            {
                "ae_pixel_only",
                "ae_feature_small",
                "ae_feature_large",
                "hybrid_ae_v2_small",
                "hybrid_ae_v2_large",
            },
        )


class TestHistoricalLightGBMInspectability(unittest.TestCase):
    """Removing LightGBM from future generation must not break artifact access."""

    def test_historical_config_still_loads(self):
        cfg_path = os.path.join(HISTORICAL_LGB_EXP, "config.json")
        if not os.path.isfile(cfg_path):
            self.skipTest("historical artifacts not available")
        from src.experiments.config import ExperimentConfig

        with open(cfg_path) as f:
            raw = json.load(f)
        cfg = ExperimentConfig.from_dict(raw)
        self.assertEqual(cfg.model_architecture, "lightgbm")  # loads despite removal

    def test_historical_checkpoint_still_unpickles(self):
        import torch

        ckpt_path = os.path.join(
            HISTORICAL_LGB_EXP, "checkpoints", "best_checkpoint.pt"
        )
        if not os.path.isfile(ckpt_path):
            self.skipTest("historical artifacts not available")
        from src.training.models import LightGBMClassifierWrapper

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        wrapper = ckpt["model_wrapper"]
        self.assertIsInstance(wrapper, LightGBMClassifierWrapper)
        # and the loaded model can still score predictions (inspection path)
        import numpy as np

        X = np.zeros((3, 111), dtype=np.float32)
        scores = wrapper.predict_proba(X)
        self.assertEqual(scores.shape, (3,))

    def test_future_training_of_lightgbm_is_blocked(self):
        from src.forensics.train_run import validate_forensic_experiment_config
        from src.experiments.config import ExperimentConfig

        cfg = ExperimentConfig(
            experiment_id="future_lgb",
            pipeline="forensic",
            feature_representation={"budget": 8},
            model_architecture="lightgbm",
        )
        with self.assertRaises(ValueError):
            validate_forensic_experiment_config(cfg, device="cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)