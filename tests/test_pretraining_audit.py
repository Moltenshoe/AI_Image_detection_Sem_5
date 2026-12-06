"""Comprehensive Pre-Training Audit Tests for All Three Runners & Resource Safety."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.ae.train_run import (
    _is_experiment_completed as ae_is_completed,
    preflight_ae,
    run_ae_experiment,
)
from src.experiments.config import ExperimentConfig
from src.experiments.registry import build_default_registry
from src.forensics.train_run import (
    _is_experiment_completed as forensic_is_completed,
    preflight_forensics,
)
from src.rgb.train_run import (
    _is_experiment_completed as rgb_is_completed,
    preflight_rgb,
    run_rgb_experiment,
    validate_rgb_experiment_config,
)
from src.training.resource_safety import (
    PREDICTION_COLUMNS,
    MemoryGuard,
    ResourceLimitError,
    ResourceSafetyPolicy,
    atomic_torch_save,
    atomic_write_json,
    atomic_write_parquet,
    check_local_torchvision_weights,
    check_python_dependencies,
    validate_prediction_dataframe,
)


class TestPretrainingAudit(unittest.TestCase):
    """Tests for resource safety, preflight, atomic I/O, resume integrity, and RGB/AE smoke runs."""

    def test_01_atomic_writes_leave_no_temp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            j_path = os.path.join(tmp, "a.json")
            t_path = os.path.join(tmp, "b.pt")
            p_path = os.path.join(tmp, "c.parquet")

            atomic_write_json({"ok": True}, j_path)
            atomic_torch_save({"w": torch.tensor([1.0, 2.0])}, t_path)
            df = pd.DataFrame(
                {
                    "sample_idx": [0, 1],
                    "image_id": ["validation_000000", "validation_000001"],
                    "split": ["validation", "validation"],
                    "label_a": [0, 1],
                    "label_b": [0, 1],
                    "generator_name": ["Real", "SD2.1"],
                    "raw_score": [0.1, 0.9],
                }
            )
            atomic_write_parquet(df, p_path)

            self.assertTrue(os.path.isfile(j_path))
            self.assertTrue(os.path.isfile(t_path))
            self.assertTrue(os.path.isfile(p_path))
            self.assertFalse(os.path.exists(f"{j_path}.tmp"))
            self.assertFalse(os.path.exists(f"{t_path}.tmp"))
            self.assertFalse(os.path.exists(f"{p_path}.tmp"))
            loaded_df = pq.read_table(p_path).to_pandas()
            self.assertEqual(tuple(loaded_df.columns), PREDICTION_COLUMNS)

    def test_02_memory_guard_ram_limits(self) -> None:
        guard = MemoryGuard(ResourceSafetyPolicy(min_available_ram_gb=1.0, max_process_ram_gb=16.0))
        snap = guard.check_ram("ok_check")
        self.assertIn("sys_available_ram_mb", snap)
        self.assertIn("process_rss_mb", snap)

        # Force process RSS ceiling violation
        strict_guard = MemoryGuard(ResourceSafetyPolicy(min_available_ram_gb=0.1, max_process_ram_gb=0.001))
        with self.assertRaises(ResourceLimitError):
            strict_guard.check_ram("exceed_rss")

    def test_03_prediction_schema_validation(self) -> None:
        good = pd.DataFrame(
            {
                "sample_idx": [0, 1],
                "image_id": ["validation_000000", "validation_000001"],
                "split": ["validation", "validation"],
                "label_a": [0, 1],
                "label_b": [0, 2],
                "generator_name": ["Real", "SDXL"],
                "raw_score": [0.2, 0.8],
            }
        )
        out = validate_prediction_dataframe(good, expected_split="validation", expected_count=2)
        self.assertEqual(len(out), 2)

        # Duplicate sample_idx must fail
        dup = pd.concat([good, good.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_prediction_dataframe(dup, expected_split="validation")

        # NaN raw_score must fail
        bad_nan = good.copy()
        bad_nan.loc[0, "raw_score"] = np.nan
        with self.assertRaises(ValueError):
            validate_prediction_dataframe(bad_nan, expected_split="validation")

        # Test split contamination must fail
        bad_split = good.copy()
        bad_split["split"] = "test"
        with self.assertRaises(ValueError):
            validate_prediction_dataframe(bad_split, expected_split="validation")

    def test_04_preflight_checks_and_catboost_detection(self) -> None:
        # Forensics preflight must fail upfront when catboost is missing
        with patch.dict(sys.modules, {"catboost": None}):
            with self.assertRaises(ImportError) as ctx:
                preflight_forensics()
            self.assertIn("catboost", str(ctx.exception).lower())

        # Local torchvision weights must exist without downloading
        weights = check_local_torchvision_weights(["mobilenet_v3_small", "mobilenet_v3_large"])
        self.assertEqual(len(weights), 2)

        # RGB and AE preflight must pass on this environment
        reg = build_default_registry()
        rgb_pf = preflight_rgb(reg.filter(pipeline="rgb"))
        self.assertEqual(rgb_pf["pipeline"], "rgb")
        ae_pf = preflight_ae(reg.filter(group="ae_v2"))
        self.assertEqual(ae_pf["pipeline"], "ae")

    def test_05_config_mismatch_blocks_stale_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "exp")
            os.makedirs(os.path.join(exp_dir, "checkpoints"), exist_ok=True)
            cfg1 = ExperimentConfig(
                experiment_id="mismatch_test",
                pipeline="rgb",
                resolution=128,
                feature_representation={"mode": "D"},
                model_architecture="mobilenet_v3",
                model_variant="small",
                output_dir=exp_dir,
            )
            cfg1.save(os.path.join(exp_dir, "config.json"))
            atomic_write_json({"status": "completed"}, os.path.join(exp_dir, "experiment_metadata.json"))
            for fname in (
                "checkpoints/best_checkpoint.pt",
                "training_history.json",
                "validation_results.json",
                "validation_predictions.parquet",
            ):
                with open(os.path.join(exp_dir, fname), "w") as f:
                    f.write("ok")

            self.assertTrue(rgb_is_completed(exp_dir, expected_config=cfg1))

            cfg2 = ExperimentConfig(
                experiment_id="mismatch_test",
                pipeline="rgb",
                resolution=256,  # Changed!
                feature_representation={"mode": "D"},
                model_architecture="mobilenet_v3",
                model_variant="small",
                output_dir=exp_dir,
            )
            with self.assertRaises(ValueError):
                rgb_is_completed(exp_dir, expected_config=cfg2)

    def test_06_rgb_runner_smoke_resume_and_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "rgb_smoke")
            cfg = ExperimentConfig(
                experiment_id="smoke_rgb_mode_D",
                pipeline="rgb",
                resolution=128,
                train_fraction=0.25,
                feature_representation={"mode": "D"},
                model_architecture="mobilenet_v3",
                model_variant="small",
                batch_size=8,
                max_epochs=1,
                use_amp=False,
                output_dir=exp_dir,
            )
            validate_rgb_experiment_config(cfg)
            res = run_rgb_experiment(
                cfg,
                resume=False,
                device="cpu",
                num_workers=0,
                initial_batch_size=8,
                max_train_samples=16,
                max_val_samples=12,
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["actual_batch_size"], 8)
            self.assertFalse(os.path.isfile(os.path.join(exp_dir, "test_results.json")))

            pred_df = pq.read_table(os.path.join(exp_dir, "validation_predictions.parquet")).to_pandas()
            self.assertEqual(tuple(pred_df.columns), PREDICTION_COLUMNS)
            self.assertEqual(len(pred_df), 12)

            # Resume skips completed run
            res2 = run_rgb_experiment(cfg, resume=True, device="cpu", num_workers=0)
            self.assertEqual(res2["status"], "skipped_completed")

    def test_07_ae_runner_smoke_pixel_and_feature_no_test_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for exp_id, pipe, arch, var, rep in (
                ("ae_pixel_only", "ae", "cae", "default", {"ae_mode": "pixel"}),
                ("ae_feature_small", "ae", "feature_ae", "small", {"ae_mode": "feature", "backbone": "mobilenet_v3_small"}),
            ):
                exp_dir = os.path.join(tmp, exp_id)
                cfg = ExperimentConfig(
                    experiment_id=exp_id,
                    pipeline=pipe,  # type: ignore[arg-type]
                    resolution=256,
                    train_fraction=1.0,
                    feature_representation=rep,
                    model_architecture=arch,
                    model_variant=var,
                    batch_size=4,
                    max_epochs=1,
                    validation_protocol="ae_three_way_split",
                    output_dir=exp_dir,
                )
                res = run_ae_experiment(
                    cfg,
                    resume=False,
                    device="cpu",
                    num_workers=0,
                    pixel_batch_size=4,
                    feature_batch_size=8,
                    feature_cache_dir=os.path.join(tmp, "ae_cache"),
                    max_train_samples=16,
                    max_val_samples=20,
                )
                self.assertEqual(res["status"], "completed")
                self.assertFalse(os.path.isfile(os.path.join(exp_dir, "test_results.json")))
                self.assertFalse(os.path.isfile(os.path.join(exp_dir, "test_scores.csv")))

                pred_df = pq.read_table(os.path.join(exp_dir, "validation_predictions.parquet")).to_pandas()
                self.assertEqual(tuple(pred_df.columns), PREDICTION_COLUMNS)
                self.assertEqual(len(pred_df), 20)

                # Verify independent Real & AI checkpoints exist
                ckpts = os.listdir(os.path.join(exp_dir, "checkpoints"))
                self.assertTrue(any("real_" in c and c.endswith("_best.pt") for c in ckpts))
                self.assertTrue(any("ai_" in c and c.endswith("_best.pt") for c in ckpts))

                # Resume skips completed run
                res2 = run_ae_experiment(cfg, resume=True, device="cpu", num_workers=0)
                self.assertEqual(res2["status"], "skipped_completed")


if __name__ == "__main__":
    unittest.main()
