"""Lightweight unit and smoke tests for the Class-Specific CAE Pipeline (Phases 1-7)."""

from __future__ import annotations

import os
import tempfile
import unittest

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.ae.dataset import AEDictAdapter
from src.ae.evaluation import (
    evaluate_with_frozen_threshold,
    save_evaluation_plots,
    save_score_table,
    save_selected_residual_visualizations,
    select_validation_threshold,
)
from src.ae.inference import (
    DualAEInference,
    compute_decision_score,
    compute_per_image_mse,
)
from src.ae.model import CAEConfig, ConvolutionalAutoencoder
from src.ae.trainer import AETrainConfig, AETrainer, load_ae_from_checkpoint
from src.data.materializer import PREPROCESSING_VERSION


class _SyntheticDictDataset(torch.utils.data.Dataset):
    """Tiny in-memory dict dataset matching AEDictAdapter's sample contract."""

    def __init__(self, images: torch.Tensor, labels: list[int], split: str) -> None:
        self.images = images
        self.labels = labels
        self.split = split

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "image": self.images[idx],
            "label_a": int(self.labels[idx]),
            "sample_idx": idx,
            "image_id": f"{self.split}_{idx:06d}",
            "split": self.split,
        }


class TestCAEPipeline(unittest.TestCase):
    """Tests covering CAE architecture, adapter, training, scoring, and evaluation."""

    def test_01_model_shape_bottleneck_and_range(self):
        cfg = CAEConfig()
        model = ConvolutionalAutoencoder(cfg)
        x = torch.rand(2, 3, 256, 256)
        z = model.encode(x)
        self.assertEqual(z.shape, (2, 256, 8, 8))
        out = model(x)
        self.assertEqual(out.shape, (2, 3, 256, 256))
        self.assertGreaterEqual(out.min().item(), 0.0)
        self.assertLessEqual(out.max().item(), 1.0)

    def test_02_independent_model_initialization(self):
        cfg = CAEConfig()
        real_ae = ConvolutionalAutoencoder(cfg)
        ai_ae = ConvolutionalAutoencoder(cfg)
        diffs = [
            not torch.equal(p1, p2)
            for p1, p2 in zip(real_ae.parameters(), ai_ae.parameters())
        ]
        self.assertTrue(any(diffs), "Two CAE instances must have independent weights.")

    def test_03_forward_backward_finite_loss_and_grads(self):
        model = ConvolutionalAutoencoder()
        x = torch.rand(2, 3, 256, 256)
        recon = model(x)
        loss = torch.nn.functional.mse_loss(recon, x)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Missing gradient for {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {name}")

    def test_04_dict_adapter_contract_and_class_filtering(self):
        real_ds = AEDictAdapter(split="train", class_filter="real")
        ai_ds = AEDictAdapter(split="train", class_filter="ai")
        val_ds = AEDictAdapter(split="validation", class_filter=None)

        self.assertEqual(len(real_ds), 7000)
        self.assertEqual(len(ai_ds), 35000)
        self.assertEqual(len(val_ds), 9000)

        s_real = real_ds[0]
        self.assertEqual(
            set(s_real.keys()),
            {"image", "label_a", "sample_idx", "image_id", "split"},
        )
        self.assertEqual(s_real["image"].shape, (3, 256, 256))
        self.assertEqual(s_real["image"].dtype, torch.float32)
        self.assertGreaterEqual(s_real["image"].min().item(), 0.0)
        self.assertLessEqual(s_real["image"].max().item(), 1.0)
        self.assertEqual(s_real["label_a"], 0)
        self.assertEqual(s_real["split"], "train")
        self.assertEqual(s_real["image_id"], f"train_{s_real['sample_idx']:06d}")

        s_ai = ai_ds[0]
        self.assertEqual(s_ai["label_a"], 1)
        self.assertEqual(s_ai["split"], "train")

        s_val = val_ds[0]
        self.assertEqual(s_val["split"], "validation")
        self.assertEqual(s_val["image_id"], "validation_000000")

    def test_05_mse_and_score_direction(self):
        x = torch.zeros(2, 3, 256, 256)
        recon_good = torch.zeros(2, 3, 256, 256)
        recon_bad = torch.ones(2, 3, 256, 256) * 0.5

        e_good = compute_per_image_mse(x, recon_good)
        e_bad = compute_per_image_mse(x, recon_bad)
        self.assertTrue(torch.allclose(e_good, torch.zeros(2)))
        self.assertTrue(torch.allclose(e_bad, torch.full((2,), 0.25)))

        # AI AE reconstructs better (e_real > e_ai) -> positive score
        score_ai_better = compute_decision_score(e_bad, e_good, epsilon=1e-8)
        self.assertTrue((score_ai_better > 0).all())

        # Real AE reconstructs better (e_real < e_ai) -> negative score
        score_real_better = compute_decision_score(e_good, e_bad, epsilon=1e-8)
        self.assertTrue((score_real_better < 0).all())

        # Equal errors -> score == 0
        score_eq = compute_decision_score(e_bad, e_bad, epsilon=1e-8)
        self.assertTrue(torch.allclose(score_eq, torch.zeros(2)))

    def test_06_threshold_selection_and_frozen_test_eval(self):
        val_df = pd.DataFrame({
            "sample_idx": [0, 1, 2, 3],
            "image_id": ["validation_000000", "validation_000001", "validation_000002", "validation_000003"],
            "split": ["validation"] * 4,
            "label_a": [0, 0, 1, 1],
            "error_real": [0.01, 0.02, 0.20, 0.25],
            "error_ai": [0.20, 0.25, 0.01, 0.02],
            "score": [-2.9, -2.5, 2.9, 2.5],
        })
        thr_info = select_validation_threshold(val_df, criterion="balanced_accuracy")
        self.assertEqual(thr_info["val_roc_auc"], 1.0)
        self.assertEqual(thr_info["val_balanced_accuracy"], 1.0)

        test_df = pd.DataFrame({
            "sample_idx": [0, 1, 2, 3],
            "image_id": ["test_000000", "test_000001", "test_000002", "test_000003"],
            "split": ["test"] * 4,
            "label_a": [0, 0, 1, 1],
            "error_real": [0.01, 0.02, 0.20, 0.25],
            "error_ai": [0.20, 0.25, 0.01, 0.02],
            "score": [-2.8, -2.2, 2.8, 2.2],
        })
        res = evaluate_with_frozen_threshold(test_df, threshold=thr_info["threshold"])
        self.assertEqual(res["metrics"]["roc_auc"], 1.0)
        self.assertEqual(res["metrics"]["balanced_accuracy"], 1.0)
        self.assertIn("prediction", res["scored_df"].columns)

    def test_07_cpu_smoke_training_checkpoint_and_outputs(self):
        torch.manual_seed(123)
        real_imgs = torch.rand(4, 3, 256, 256) * 0.3
        ai_imgs = torch.rand(4, 3, 256, 256) * 0.3 + 0.5
        val_imgs = torch.cat([real_imgs[:2], ai_imgs[:2]], dim=0)
        val_labels = [0, 0, 1, 1]

        real_train_loader = DataLoader(
            _SyntheticDictDataset(real_imgs, [0] * 4, "train"), batch_size=2, shuffle=False
        )
        real_val_loader = DataLoader(
            _SyntheticDictDataset(real_imgs[:2], [0, 0], "validation"), batch_size=2, shuffle=False
        )
        ai_train_loader = DataLoader(
            _SyntheticDictDataset(ai_imgs, [1] * 4, "train"), batch_size=2, shuffle=False
        )
        ai_val_loader = DataLoader(
            _SyntheticDictDataset(ai_imgs[:2], [1, 1], "validation"), batch_size=2, shuffle=False
        )
        shared_val_loader = DataLoader(
            _SyntheticDictDataset(val_imgs, val_labels, "validation"), batch_size=2, shuffle=False
        )

        # Verify class purity guard rejects mixed labels
        bad_trainer = AETrainer(
            ConvolutionalAutoencoder(),
            target_class="real",
            train_config=AETrainConfig(max_epochs=1, device="cpu", use_amp=False),
        )
        with self.assertRaises(ValueError):
            bad_trainer.train_one_epoch(ai_train_loader)

        with tempfile.TemporaryDirectory() as tmpdir:
            t_cfg = AETrainConfig(
                max_epochs=2, batch_size=2, early_stopping_patience=2,
                device="cpu", use_amp=False, seed=42,
            )
            real_trainer = AETrainer(
                ConvolutionalAutoencoder(), target_class="real",
                train_config=t_cfg, checkpoint_dir=tmpdir,
            )
            real_res = real_trainer.fit(real_train_loader, real_val_loader)

            ai_trainer = AETrainer(
                ConvolutionalAutoencoder(), target_class="ai",
                train_config=t_cfg, checkpoint_dir=tmpdir,
            )
            ai_res = ai_trainer.fit(ai_train_loader, ai_val_loader)

            # Checkpoint metadata & load verification
            loaded_real, payload = load_ae_from_checkpoint(
                real_res["best_checkpoint_path"], device="cpu"
            )
            loaded_ai, _ = load_ae_from_checkpoint(
                ai_res["best_checkpoint_path"], device="cpu"
            )
            self.assertEqual(payload["preprocessing_version"], PREPROCESSING_VERSION)
            self.assertEqual(payload["target_class"], "real")
            self.assertEqual(payload["dataset_split"], "train")
            self.assertEqual(payload["seed"], 42)
            self.assertIn("model_config", payload)
            self.assertIn("train_config", payload)

            # Dual inference + residuals + plots + score table
            infer = DualAEInference(loaded_real, loaded_ai, device="cpu", use_amp=False)
            val_df = infer.score_loader(shared_val_loader, default_split="validation")
            self.assertEqual(len(val_df), 4)

            thr = select_validation_threshold(val_df)
            eval_out = evaluate_with_frozen_threshold(val_df, thr["threshold"])
            csv_path = save_score_table(
                eval_out["scored_df"], os.path.join(tmpdir, "val_scores.csv")
            )
            self.assertTrue(os.path.isfile(csv_path))

            plots = save_evaluation_plots(eval_out["scored_df"], tmpdir, prefix="val")
            self.assertEqual(len(plots), 4)

            vis = save_selected_residual_visualizations(
                loaded_real, loaded_ai, shared_val_loader, tmpdir, max_per_class=1, device="cpu"
            )
            self.assertEqual(len(vis), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_08_cuda_amp_smoke(self):
        real_imgs = torch.rand(2, 3, 256, 256)
        train_loader = DataLoader(
            _SyntheticDictDataset(real_imgs, [0, 0], "train"), batch_size=2, shuffle=False
        )
        val_loader = DataLoader(
            _SyntheticDictDataset(real_imgs, [0, 0], "validation"), batch_size=2, shuffle=False
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            t_cfg = AETrainConfig(
                max_epochs=1, batch_size=2, device="cuda", use_amp=True, seed=42
            )
            trainer = AETrainer(
                ConvolutionalAutoencoder(), target_class="real",
                train_config=t_cfg, checkpoint_dir=tmpdir,
            )
            res = trainer.fit(train_loader, val_loader)
            self.assertEqual(res["epochs_ran"], 1)
            self.assertTrue(os.path.isfile(res["best_checkpoint_path"]))


if __name__ == "__main__":
    unittest.main()
