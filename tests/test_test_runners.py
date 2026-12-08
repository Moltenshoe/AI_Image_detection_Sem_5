"""Controlled Verification Tests for All Four Standalone test_run.py Entry Points."""

from __future__ import annotations

import importlib
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.ae.test_run import run_ae_test_evaluation
from src.ae.train_run import run_ae_experiment
from src.experiments.config import ExperimentConfig
from src.forensics.test_run import run_forensic_test_evaluation
from src.forensics.train_run import preflight_forensics, run_forensic_experiment
from src.fusion.evaluation import run_late_fusion_from_aligned_dfs
from src.fusion.predictors import align_pipeline_predictions
from src.fusion.test_run import run_fusion_test_evaluation
from src.rgb.test_run import run_rgb_test_evaluation
from src.rgb.train_run import run_rgb_experiment
from src.training.resource_safety import PREDICTION_COLUMNS

EXPECTED_TEST_FILES = (
    "metrics.json",
    "predictions.parquet",
    "per_generator_metrics.csv",
    "confusion_matrix.png",
    "roc_curve.png",
    "precision_recall_curve.png",
    "score_distribution.png",
    "report.md",
)


class TestStandaloneTestRunners(unittest.TestCase):
    """Verifies imports, error handling, and small controlled end-to-end test_run.py execution."""

    def test_01_all_seven_entry_points_import_cleanly(self) -> None:
        modules = (
            "src.forensics.train_run",
            "src.rgb.train_run",
            "src.ae.train_run",
            "src.forensics.test_run",
            "src.rgb.test_run",
            "src.ae.test_run",
            "src.fusion.test_run",
        )
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            self.assertTrue(hasattr(mod, "main"), msg=f"{mod_name} missing main()")

    def test_02_catboost_and_forensics_preflight_in_venv(self) -> None:
        pf = preflight_forensics()
        self.assertIn("catboost", pf["package_versions"])
        self.assertIsNotNone(pf["package_versions"]["catboost"])

    def test_03_missing_checkpoints_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = os.path.join(tmp, "does_not_exist")
            with self.assertRaises(FileNotFoundError):
                run_forensic_test_evaluation(experiment_dir=missing_dir, output_root=tmp)
            with self.assertRaises(FileNotFoundError):
                run_rgb_test_evaluation(experiment_dir=missing_dir, output_root=tmp)
            with self.assertRaises(FileNotFoundError):
                run_ae_test_evaluation(experiment_dir=missing_dir, output_root=tmp)
            with self.assertRaises(FileNotFoundError):
                run_fusion_test_evaluation(
                    forensic_exp_dir=missing_dir,
                    rgb_exp_dir=missing_dir,
                    ae_exp_dir=missing_dir,
                    fusion_cal_dir=missing_dir,
                    output_root=tmp,
                )

    def test_04_end_to_end_controlled_smoke_for_all_four_test_runners(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            f_dir = os.path.join(tmp, "exp_forensic")
            r_dir = os.path.join(tmp, "exp_rgb")
            a_dir = os.path.join(tmp, "exp_ae_hybrid")
            eval_root = os.path.join(tmp, "evaluation")
            fusion_cal_dir = os.path.join(tmp, "fusion_cal")

            # 1. Train tiny controlled Forensics model
            f_cfg = ExperimentConfig(
                experiment_id="smoke_f_test",
                pipeline="forensic",
                resolution=256,
                train_fraction=0.25,
                feature_representation={"budget": 16},
                model_architecture="xgboost",
                model_variant="default",
                model_params={"n_estimators": 20, "max_depth": 4, "max_bin": 64, "n_jobs": 4},
                output_dir=f_dir,
            )
            run_forensic_experiment(
                f_cfg,
                device="cpu",
                feature_cache_dir=os.path.join(tmp, "f_cache"),
                max_train_samples=60,
                max_val_samples=20,
            )

            # 2. Train tiny controlled RGB model
            r_cfg = ExperimentConfig(
                experiment_id="smoke_r_test",
                pipeline="rgb",
                resolution=128,
                train_fraction=0.25,
                feature_representation={"input": "rgb_pid"},
                model_architecture="mobilenet_v3",
                model_variant="small",
                batch_size=4,
                max_epochs=1,
                use_amp=(dev == "cuda"),
                output_dir=r_dir,
            )
            run_rgb_experiment(
                r_cfg,
                device=dev,
                num_workers=0,
                initial_batch_size=4,
                max_train_samples=12,
                max_val_samples=20,
            )

            # 3. Train tiny controlled Hybrid AE model
            a_cfg = ExperimentConfig(
                experiment_id="smoke_a_test",
                pipeline="hybrid",
                resolution=256,
                train_fraction=1.0,
                feature_representation={"ae_mode": "hybrid", "backbone": "mobilenet_v3_small", "fusion_subset": "all_6"},
                model_architecture="hybrid_ae_v2",
                model_variant="small",
                batch_size=2,
                max_epochs=1,
                validation_protocol="ae_three_way_split",
                output_dir=a_dir,
            )
            run_ae_experiment(
                a_cfg,
                device=dev,
                num_workers=0,
                pixel_batch_size=2,
                feature_batch_size=8,
                feature_cache_dir=os.path.join(tmp, "ae_cache"),
                max_train_samples=12,
                max_val_samples=20,
            )

            # 4. Calibrate fusion strictly on validation predictions (never test)
            f_val = pq.read_table(os.path.join(f_dir, "validation_predictions.parquet")).to_pandas()
            r_val = pq.read_table(os.path.join(r_dir, "validation_predictions.parquet")).to_pandas()
            a_val = pq.read_table(os.path.join(a_dir, "validation_predictions.parquet")).to_pandas()
            aligned_val = align_pipeline_predictions(f_val, r_val, a_val)
            cal_df = aligned_val.iloc[:10].reset_index(drop=True)
            thr_df = aligned_val.iloc[10:].reset_index(drop=True)
            run_late_fusion_from_aligned_dfs(
                cal_df=cal_df,
                thr_df=thr_df,
                test_df=None,
                output_dir=fusion_cal_dir,
                calibration_method="platt",
                threshold_criterion="balanced_accuracy",
                seed=42,
            )

            # 5. Execute all 4 test_run.py runners on small controlled test subset (12 samples)
            f_res = run_forensic_test_evaluation(
                experiment_dir=f_dir,
                output_root=os.path.join(eval_root, "forensic"),
                feature_cache_dir=os.path.join(tmp, "f_cache"),
                max_samples=12,
            )
            r_res = run_rgb_test_evaluation(
                experiment_dir=r_dir,
                output_root=os.path.join(eval_root, "rgb"),
                device=dev,
                batch_size=4,
                num_workers=0,
                max_samples=12,
            )
            a_res = run_ae_test_evaluation(
                experiment_dir=a_dir,
                output_root=os.path.join(eval_root, "ae"),
                device=dev,
                batch_size=2,
                num_workers=0,
                max_samples=12,
            )

            # Verify overwrite protection
            with self.assertRaises(FileExistsError):
                run_forensic_test_evaluation(
                    experiment_dir=f_dir,
                    output_root=os.path.join(eval_root, "forensic"),
                    overwrite=False,
                    max_samples=12,
                )

            # 6. Execute Late Fusion test_run.py using the precomputed test predictions & calibrated fusion
            fu_res = run_fusion_test_evaluation(
                run_name="smoke_fusion",
                forensic_exp_dir=f_dir,
                rgb_exp_dir=r_dir,
                ae_exp_dir=a_dir,
                fusion_cal_dir=fusion_cal_dir,
                output_root=os.path.join(eval_root, "fusion"),
                forensic_test_pred_path=f_res["predictions_path"],
                rgb_test_pred_path=r_res["predictions_path"],
                ae_test_pred_path=a_res["predictions_path"],
                device=dev,
                batch_size=4,
                num_workers=0,
                max_samples=12,
            )

            # Verify all expected artifacts exist for all 4 evaluations
            for out_d in (
                os.path.join(eval_root, "forensic", "smoke_f_test"),
                os.path.join(eval_root, "rgb", "smoke_r_test"),
                os.path.join(eval_root, "ae", "smoke_a_test"),
                os.path.join(eval_root, "fusion", "smoke_fusion"),
            ):
                for fname in EXPECTED_TEST_FILES:
                    self.assertTrue(os.path.isfile(os.path.join(out_d, fname)), msg=f"Missing {fname} in {out_d}")
                pdf = pq.read_table(os.path.join(out_d, "predictions.parquet")).to_pandas()
                self.assertEqual(tuple(pdf.columns), PREDICTION_COLUMNS)
                self.assertEqual(len(pdf), 12)
                self.assertTrue(np.all(np.isfinite(pdf["raw_score"])))

            self.assertIn("logistic_stacking", fu_res["systems"])
            self.assertIn("equal_weight", fu_res["systems"])
            self.assertIn("learned_weighted", fu_res["systems"])


if __name__ == "__main__":
    unittest.main()
