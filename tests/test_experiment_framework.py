"""Phase 7 — Verification Suite for the Multi-Experiment Training & Evaluation Framework."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from src.data.split_dataset import (
    SUPPORTED_RESOLUTIONS,
    SUPPORTED_TRAIN_FRACTIONS,
    SplitImageDataset,
    build_stratified_subset_indices,
    create_dataloader,
)
from src.evaluation.analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from src.evaluation.comparison import compare_experiments
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import compute_binary_metrics, select_threshold_on_validation
from src.evaluation.report import generate_markdown_report
from src.experiments.config import (
    ExperimentConfig,
    validate_checkpoint_compatibility,
    validate_feature_cache_compatibility,
)
from src.experiments.registry import build_default_registry
from src.forensics.pipeline import ForensicPipeline
from src.rgb.split_dataset import MODE_CHANNELS, RGBSplitDataset
from src.training.forensic_features import load_or_extract_forensic_split, resolve_forensic_feature_names
from src.training.models import build_model
from src.training.runner import run_experiment
from src.training.trainer import PyTorchTrainer


class TestExperimentFramework(unittest.TestCase):
    """Covers all 15 verification requirements for Phases 2-6."""

    def test_01_split_loading_and_counts(self) -> None:
        tr = SplitImageDataset("train", resolution=256)
        va = SplitImageDataset("validation", resolution=256)
        te = SplitImageDataset("test", resolution=256)
        self.assertEqual(len(tr), 42000)
        self.assertEqual(len(va), 9000)
        self.assertEqual(len(te), 45000)
        self.assertTrue(tr._is_materialized)
        self.assertFalse(va._is_materialized)
        self.assertFalse(te._is_materialized)

    def test_02_labels_and_sample_identities(self) -> None:
        va = SplitImageDataset("validation", resolution=256, return_metadata=True)
        img, label_a, meta = va[0]
        self.assertEqual(img.shape, (3, 256, 256))
        self.assertIn(label_a, (0, 1))
        self.assertEqual(meta["sample_idx"], 0)
        self.assertEqual(meta["image_id"], "validation_000000")
        self.assertEqual(meta["split"], "validation")
        self.assertIn("label_b", meta)
        self.assertIn("generator_name", meta)

    def test_03_no_split_overlap_and_subset_isolation(self) -> None:
        tr = SplitImageDataset("train", resolution=256)
        va = SplitImageDataset("validation", resolution=256)
        te = SplitImageDataset("test", resolution=256)
        self.assertTrue(set(tr.image_ids).isdisjoint(set(va.image_ids)))
        self.assertTrue(set(tr.image_ids).isdisjoint(set(te.image_ids)))
        self.assertTrue(set(va.image_ids).isdisjoint(set(te.image_ids)))
        with self.assertRaises(ValueError):
            build_stratified_subset_indices([0, 1, 0, 1], 0.5, split="validation")
        with self.assertRaises(ValueError):
            SplitImageDataset("validation", train_fraction=0.5)

    def test_04_deterministic_stratified_sampling(self) -> None:
        tr_full = SplitImageDataset("train", resolution=256)
        full_ratio = float(np.mean(tr_full.labels))
        for frac in SUPPORTED_TRAIN_FRACTIONS:
            s1 = SplitImageDataset("train", resolution=256, train_fraction=frac, subset_seed=42)
            s2 = SplitImageDataset("train", resolution=256, train_fraction=frac, subset_seed=42)
            self.assertEqual(s1.sample_idxs, s2.sample_idxs)
            self.assertEqual(len(s1), round(42000 * frac))
            sub_ratio = float(np.mean(s1.labels))
            self.assertAlmostEqual(sub_ratio, full_ratio, places=3)

    def test_05_resolution_handling(self) -> None:
        forensic_pipe = ForensicPipeline(branches=("A", "B", "C_LBP", "D_MFR", "E"))
        for res in SUPPORTED_RESOLUTIONS:
            ds_rgb = RGBSplitDataset("validation", input_kind="rgb_pid", resolution=res, return_metadata=True)
            x, _, _ = ds_rgb[0]
            self.assertEqual(x.shape, (6, res, res))
            ds_img = SplitImageDataset("validation", resolution=res)
            img, _ = ds_img[0]
            self.assertEqual(img.shape, (3, res, res))
            feats = forensic_pipe.extract(img)
            self.assertEqual(len(feats), 111)
            self.assertTrue(all(np.isfinite(v) for v in feats.values()))

    def test_06_feature_representation_selection(self) -> None:
        for budget in (8, 16, 32, 64, 111):
            names = resolve_forensic_feature_names({"budget": budget})
            self.assertEqual(len(names), budget)
        for kind, ch in MODE_CHANNELS.items():
            ds = RGBSplitDataset("validation", input_kind=kind, resolution=128, return_metadata=False)
            x, _ = ds[0]
            self.assertEqual(x.shape, (ch, 128, 128))
        for legacy_mode in ("B", "D"):
            with self.assertRaises(ValueError):
                RGBSplitDataset("validation", mode=legacy_mode, resolution=128)

    def test_07_model_input_output_shapes(self) -> None:
        for arch, var in (("mobilenet_v3", "small"), ("mobilenet_v3", "large"), ("shufflenet_v2", "small"), ("shufflenet_v2", "large")):
            for kind, ch in (("rgb", 3), ("rgb_pid", 6)):
                cfg = ExperimentConfig(
                    experiment_id=f"test_{arch}_{var}_{kind}",
                    pipeline="rgb",
                    resolution=128,
                    feature_representation={"input": kind},
                    model_architecture=arch,
                    model_variant=var,
                )
                model = build_model(cfg)
                out = model(torch.randn(2, ch, 128, 128))
                self.assertEqual(out.shape, (2, 1))

        for var in ("small", "large"):
            cfg_mlp = ExperimentConfig(
                experiment_id=f"test_mlp_{var}",
                pipeline="forensic",
                feature_representation={"budget": 16},
                model_architecture="tiny_mlp",
                model_variant=var,
            )
            mlp = build_model(cfg_mlp, input_dim=16)
            self.assertEqual(mlp(torch.randn(4, 16)).shape, (4, 1))

    def test_08_and_09_checkpoint_save_load_resumption_and_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExperimentConfig(
                experiment_id="smoke_mlp_resume",
                pipeline="forensic",
                resolution=256,
                feature_representation={"budget": 16},
                model_architecture="tiny_mlp",
                model_variant="small",
                batch_size=16,
                max_epochs=2,
                use_amp=False,
                output_dir=os.path.join(tmp, "exp"),
            )
            X = torch.randn(48, 16)
            y = torch.cat([torch.zeros(24, dtype=torch.long), torch.ones(24, dtype=torch.long)])
            tr_loader = create_dataloader(TensorDataset(X, y), batch_size=16, shuffle=True)
            va_loader = create_dataloader(TensorDataset(X, y), batch_size=16, shuffle=False)

            model = build_model(cfg, input_dim=16)
            trainer = PyTorchTrainer(model, cfg, device="cpu")
            res1 = trainer.fit(tr_loader, va_loader, resume=False)
            self.assertEqual(res1["epochs_run"], 2)
            self.assertTrue(os.path.isfile(res1["best_checkpoint"]))
            self.assertTrue(os.path.isfile(res1["last_checkpoint"]))

            # Resume for 2 more epochs
            cfg.max_epochs = 4
            model2 = build_model(cfg, input_dim=16)
            trainer2 = PyTorchTrainer(model2, cfg, device="cpu")
            res2 = trainer2.fit(tr_loader, va_loader, resume=True)
            self.assertEqual(res2["epochs_run"], 4)
            self.assertGreater(res2["optimizer_steps"], res1["optimizer_steps"])

            # Incompatible config must be rejected
            bad_cfg = ExperimentConfig(
                experiment_id="smoke_mlp_resume",
                pipeline="forensic",
                resolution=128,
                feature_representation={"budget": 16},
                model_architecture="tiny_mlp",
                model_variant="small",
            )
            ckpt = torch.load(res1["best_checkpoint"], map_location="cpu", weights_only=False)
            with self.assertRaises(ValueError):
                validate_checkpoint_compatibility(ckpt, bad_cfg)
            with self.assertRaises(ValueError):
                validate_feature_cache_compatibility(
                    {"feature_cache_key": cfg.feature_cache_key()}, bad_cfg
                )

    def test_10_test_set_isolation(self) -> None:
        cfg = ExperimentConfig(
            experiment_id="iso_test",
            pipeline="rgb",
            resolution=128,
            feature_representation={"input": "rgb"},
            model_architecture="mobilenet_v3",
            model_variant="small",
            max_epochs=1,
            use_amp=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg.output_dir = tmp
            cfg.checkpoint_dir = os.path.join(tmp, "checkpoints")
            model = build_model(cfg)
            trainer = PyTorchTrainer(model, cfg, device="cpu")
            test_ds = SplitImageDataset("test", resolution=128)
            test_loader = create_dataloader(test_ds, batch_size=4)
            with self.assertRaises(ValueError):
                trainer.fit(test_loader, test_loader)

        with self.assertRaises(ValueError):
            select_threshold_on_validation(np.array([0, 1]), np.array([0.1, 0.9]), split="test")

    def test_11_12_13_metrics_threshold_and_generator_analysis(self) -> None:
        y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95])
        thr_info = select_threshold_on_validation(y_true, y_score, split="validation")
        thr = thr_info["threshold"]
        self.assertGreater(thr, 0.4)
        self.assertLess(thr, 0.6)

        m = compute_binary_metrics(y_true, y_score, threshold=thr)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["roc_auc"], 1.0)
        self.assertAlmostEqual(m["pr_auc"], 1.0)
        self.assertEqual(m["fpr_real"], 0.0)
        self.assertEqual(m["fnr_ai"], 0.0)

        df = pd.DataFrame({
            "sample_idx": list(range(8)),
            "image_id": [f"val_{i:06d}" for i in range(8)],
            "label_a": y_true,
            "label_b": [0, 0, 0, 1, 1, 2, 2, 3],
            "generator_name": ["Real", "Real", "Real", "SD2.1", "SD2.1", "SDXL", "SDXL", "SD3"],
            "score": y_score,
        })
        gen = analyze_by_generator(df, thr)
        self.assertEqual({g["generator_name"] for g in gen}, {"Real", "SD2.1", "SDXL", "SD3"})
        r_vs_a = analyze_real_vs_ai(df, thr)
        self.assertEqual(r_vs_a["real"]["count"], 3)
        self.assertEqual(r_vs_a["ai"]["count"], 5)
        errs = analyze_errors(df, thr)
        self.assertEqual(errs["false_positive_count"], 0)
        self.assertEqual(errs["false_negative_count"], 0)

    def test_14_end_to_end_forensic_smoke_and_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp1_dir = os.path.join(tmp, "exp1")
            exp2_dir = os.path.join(tmp, "exp2")
            cfg1 = ExperimentConfig(
                experiment_id="smoke_lgb_b16",
                pipeline="forensic",
                resolution=256,
                train_fraction=1.0,
                feature_representation={"budget": 16},
                model_architecture="lightgbm",
                model_variant="small",
                model_params={"n_estimators": 10},
                output_dir=exp1_dir,
            )
            cfg2 = ExperimentConfig(
                experiment_id="smoke_mlp_b16",
                pipeline="forensic",
                resolution=256,
                train_fraction=1.0,
                feature_representation={"budget": 16},
                model_architecture="tiny_mlp",
                model_variant="small",
                max_epochs=2,
                batch_size=16,
                use_amp=False,
                output_dir=exp2_dir,
            )
            run_experiment(cfg1, max_train_samples=60, max_val_samples=30, feature_cache_dir=None)
            run_experiment(cfg2, max_train_samples=60, max_val_samples=30, feature_cache_dir=None)

            for exp_dir in (exp1_dir, exp2_dir):
                ev = ModelEvaluator(exp_dir, device="cpu")
                # Must refuse test evaluation before validation threshold exists
                with self.assertRaises(ValueError):
                    ev.evaluate_test(max_samples=20, feature_cache_dir=None)
                val_res = ev.evaluate_validation(max_samples=30, feature_cache_dir=None)
                self.assertIn("frozen_threshold", val_res)
                test_res = ev.evaluate_test(max_samples=20, feature_cache_dir=None)
                self.assertEqual(test_res["frozen_threshold"], val_res["frozen_threshold"])
                self.assertTrue(os.path.isfile(os.path.join(exp_dir, "validation_results.json")))
                self.assertTrue(os.path.isfile(os.path.join(exp_dir, "test_results.json")))

            comp_dir = os.path.join(tmp, "comparison")
            summary = compare_experiments([exp1_dir, exp2_dir], out_dir=comp_dir)
            report_path = generate_markdown_report(summary, out_path=os.path.join(comp_dir, "report.md"))
            self.assertEqual(summary["num_experiments"], 2)
            self.assertTrue(os.path.isfile(summary["csv_path"]))
            self.assertTrue(os.path.isfile(os.path.join(comp_dir, "comparison.json")))
            self.assertTrue(os.path.isfile(report_path))

    def test_15_ae_v2_registry_preservation(self) -> None:
        reg = build_default_registry()
        ae_exps = reg.filter(group="ae_v2")
        self.assertEqual(len(ae_exps), 5)
        for cfg in ae_exps:
            self.assertEqual(cfg.validation_protocol, "ae_three_way_split")
        with self.assertRaises(ValueError):
            ExperimentConfig(
                experiment_id="bad_ae",
                pipeline="ae",
                validation_protocol="standard_val",
            )

    def test_16_rgb_end_to_end_smoke_and_robustness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "rgb_smoke")
            cfg = ExperimentConfig(
                experiment_id="smoke_rgb_mobilenet_r128",
                pipeline="rgb",
                resolution=128,
                train_fraction=0.1,
                feature_representation={"input": "rgb_pid"},
                model_architecture="mobilenet_v3",
                model_variant="small",
                batch_size=8,
                max_epochs=1,
                use_amp=False,
                output_dir=exp_dir,
            )
            run_experiment(cfg, max_train_samples=16, max_val_samples=12)
            ev = ModelEvaluator(exp_dir, device="cpu")
            val_res = ev.evaluate_validation(
                max_samples=12,
                run_robustness=True,
                robustness_max_samples=8,
            )
            self.assertIn("frozen_threshold", val_res)
            self.assertEqual(len(val_res["robustness"]), 6)
            self.assertEqual(val_res["robustness"][0]["condition"], "Clean")
            self.assertEqual(val_res["robustness"][-1]["condition"], "Q20")
            test_res = ev.evaluate_test(max_samples=12)
            self.assertEqual(test_res["frozen_threshold"], val_res["frozen_threshold"])
            self.assertTrue(os.path.isfile(os.path.join(exp_dir, "plots", "loss_curves.png")))
            self.assertTrue(os.path.isfile(os.path.join(exp_dir, "plots", "test_roc_curve.png")))


if __name__ == "__main__":
    unittest.main()
