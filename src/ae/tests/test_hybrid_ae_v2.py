"""Unit and smoke tests for MobileNetV3 Hybrid AE v2 Pipeline."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.ae.dataset import AEDictAdapter
from src.ae.evaluation import (
    build_ablation_summary,
    evaluate_by_generator,
    evaluate_with_frozen_threshold,
    select_validation_threshold,
)
from src.ae.feature_dataset import (
    InMemoryFeatureDataset,
    extract_features_from_dataset,
    load_feature_cache,
    save_feature_cache,
)
from src.ae.feature_extractor import (
    FeatureExtractorConfig,
    MobileNetV3FeatureExtractor,
)
from src.ae.feature_model import FeatureAEConfig, FeatureAutoencoder
from src.ae.feature_trainer import (
    FeatureAETrainer,
    FeatureTrainConfig,
    load_feature_ae_from_checkpoint,
)
from src.ae.fusion import (
    FUSION_FEATURE_COLUMNS,
    FusionClassifier,
    split_validation_three_way,
    transform_fusion_features,
)
from src.ae.inference import HybridAEInference, HybridDetectorBundle
from src.ae.model import ConvolutionalAutoencoder
from src.ae.robustness import (
    PerturbedAEDataset,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_resize_perturbation,
)
from src.data.materializer import PREPROCESSING_VERSION


class TestHybridAEV2(unittest.TestCase):
    """Tests for MobileNetV3 extractors, caching, Feature AEs, Fusion, and Isolation."""

    def test_01_mobilenet_v3_large_shape_frozen_eval_and_preprocess(self):
        ext = MobileNetV3FeatureExtractor(
            backbone_name="mobilenet_v3_large", device="cpu", use_amp=False
        )
        self.assertEqual(ext.feature_dim, 960)
        ext.train(True)
        self.assertFalse(ext.features.training)
        total, trainable = ext.count_parameters()
        self.assertGreater(total, 0)
        self.assertEqual(trainable, 0)

        x = torch.rand(2, 3, 256, 256)
        x_prep = ext.preprocess(x)
        self.assertEqual(x_prep.shape, (2, 3, 224, 224))
        f1 = ext.extract(x)
        f2 = ext.extract(x)
        self.assertEqual(f1.shape, (2, 960))
        self.assertEqual(f1.dtype, torch.float32)
        self.assertTrue(torch.equal(f1, f2))

    def test_02_mobilenet_v3_small_shape_and_dynamic_dim(self):
        ext = MobileNetV3FeatureExtractor(
            backbone_name="mobilenet_v3_small", device="cpu", use_amp=False
        )
        self.assertEqual(ext.feature_dim, 576)
        x = torch.rand(2, 3, 256, 256)
        feats = ext.extract(x)
        self.assertEqual(feats.shape, (2, 576))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_03_mobilenet_v3_large_cuda(self):
        ext = MobileNetV3FeatureExtractor(
            backbone_name="mobilenet_v3_large", device="cuda", use_amp=True
        )
        x = torch.rand(2, 3, 256, 256)
        feats = ext.extract(x)
        self.assertEqual(feats.shape, (2, 960))
        self.assertEqual(feats.device.type, "cuda")
        self.assertTrue(torch.isfinite(feats).all())

    def test_04_feature_cache_creation_resume_reuse_and_invalidation(self):
        ext = MobileNetV3FeatureExtractor(
            backbone_name="mobilenet_v3_large", device="cpu", use_amp=False
        )
        base_ds = Subset(AEDictAdapter(split="validation", class_filter=None), list(range(4)))
        # Attach split attribute for Subset
        base_ds.split = "validation"  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = os.path.join(tmpdir, "val_mobilenet_v3_large.pt")
            ds1 = extract_features_from_dataset(
                base_ds, extractor=ext, batch_size=2, num_workers=0,
                cache_path=cache_path, checkpoint_every_batches=1,
            )
            self.assertTrue(os.path.isfile(cache_path))
            self.assertFalse(os.path.isfile(f"{cache_path}.partial.pt"))
            self.assertEqual(len(ds1), 4)
            self.assertEqual(ds1.features.shape, (4, 960))

            # Reuse validated cache
            ds2 = load_feature_cache(
                cache_path, expected_split="validation", extractor_config=ext.config,
                expected_num_samples=4,
            )
            self.assertTrue(torch.equal(ds1.features, ds2.features))
            self.assertEqual(ds2.sample_idxs, [0, 1, 2, 3])
            self.assertEqual(ds2.image_ids, [f"validation_{i:06d}" for i in range(4)])

            # Reject wrong split
            with self.assertRaises(ValueError):
                load_feature_cache(
                    cache_path, expected_split="test", extractor_config=ext.config
                )

            # Reject changed backbone
            small_cfg = FeatureExtractorConfig(backbone_name="mobilenet_v3_small")
            with self.assertRaises(ValueError):
                load_feature_cache(
                    cache_path, expected_split="validation", extractor_config=small_cfg
                )

    def test_05_feature_ae_dims_training_and_checkpoint(self):
        for dim, bname in [(960, "mobilenet_v3_large"), (576, "mobilenet_v3_small")]:
            cfg = FeatureAEConfig(input_dim=dim)
            m_real = FeatureAutoencoder(cfg)
            m_ai = FeatureAutoencoder(cfg)
            self.assertTrue(
                any(not torch.equal(a, b) for a, b in zip(m_real.parameters(), m_ai.parameters()))
            )
            x = torch.rand(2, dim)
            self.assertEqual(m_real(x).shape, (2, dim))

        ext_cfg = FeatureExtractorConfig(backbone_name="mobilenet_v3_large")
        f_real = torch.rand(6, 960)
        f_ai = torch.rand(6, 960) + 0.5
        real_ds = InMemoryFeatureDataset(
            f_real, [0] * 6, list(range(6)), [f"train_{i:06d}" for i in range(6)],
            "train", PREPROCESSING_VERSION, ext_cfg.backbone_name, ext_cfg.weights_id,
            ext_cfg.feature_dim, ext_cfg.preprocessing_config, ext_cfg.extractor_version,
        )
        ai_ds = InMemoryFeatureDataset(
            f_ai, [1] * 6, list(range(6, 12)), [f"train_{i:06d}" for i in range(6, 12)],
            "train", PREPROCESSING_VERSION, ext_cfg.backbone_name, ext_cfg.weights_id,
            ext_cfg.feature_dim, ext_cfg.preprocessing_config, ext_cfg.extractor_version,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ft_cfg = FeatureTrainConfig(max_epochs=2, batch_size=3, device="cpu", seed=42)
            t_real = FeatureAETrainer(
                FeatureAutoencoder(FeatureAEConfig(input_dim=960)),
                "real", ft_cfg, checkpoint_dir=tmpdir, extractor_config=ext_cfg,
            )
            with self.assertRaises(ValueError):
                t_real.train_one_epoch(DataLoader(ai_ds, batch_size=3))

            res_r = t_real.fit(DataLoader(real_ds, batch_size=3), DataLoader(real_ds, batch_size=3))
            loaded_m, payload = load_feature_ae_from_checkpoint(
                res_r["best_checkpoint_path"], device="cpu"
            )
            self.assertEqual(payload["backbone_name"], "mobilenet_v3_large")
            self.assertEqual(payload["feature_dim"], 960)
            self.assertIn("preprocessing_config", payload)
            self.assertIn("rng_state", payload)

    def test_06_three_way_validation_isolation_and_fusion_ablations(self):
        rng = np.random.default_rng(42)
        n = 60
        labels = [0] * 30 + [1] * 30
        sample_idxs = list(range(n))

        parts = split_validation_three_way(labels, sample_idxs, seed=42)
        s_ae = set(parts["ae_val"])
        s_cal = set(parts["fusion_cal"])
        s_thr = set(parts["threshold_sel"])
        self.assertEqual(len(s_ae & s_cal), 0)
        self.assertEqual(len(s_ae & s_thr), 0)
        self.assertEqual(len(s_cal & s_thr), 0)
        self.assertEqual(len(s_ae | s_cal | s_thr), n)

        lbl_arr = np.array(labels)
        e_pr = np.where(lbl_arr == 0, 0.01, 0.20) + rng.uniform(0, 0.01, n)
        e_pa = np.where(lbl_arr == 0, 0.20, 0.01) + rng.uniform(0, 0.01, n)
        e_fr = np.where(lbl_arr == 0, 0.01, 0.20) + rng.uniform(0, 0.01, n)
        e_fa = np.where(lbl_arr == 0, 0.20, 0.01) + rng.uniform(0, 0.01, n)

        val_df = pd.DataFrame({
            "sample_idx": sample_idxs,
            "image_id": [f"validation_{i:06d}" for i in range(n)],
            "split": ["validation"] * n,
            "label_a": lbl_arr,
            "error_pixel_real": e_pr,
            "error_pixel_ai": e_pa,
            "score_pixel": np.log(e_pr + 1e-8) - np.log(e_pa + 1e-8),
            "error_feature_real": e_fr,
            "error_feature_ai": e_fa,
            "score_feature": np.log(e_fr + 1e-8) - np.log(e_fa + 1e-8),
        })

        cal_df = val_df[val_df["sample_idx"].isin(s_cal)].reset_index(drop=True)
        thr_df = val_df[val_df["sample_idx"].isin(s_thr)].reset_index(drop=True)

        for subset, expected_cols in [("all_6", 6), ("log_errors_4", 4), ("scores_2", 2)]:
            X = transform_fusion_features(cal_df, feature_subset=subset)  # type: ignore[arg-type]
            self.assertEqual(X.shape[1], expected_cols)
            clf = FusionClassifier(model_type="logistic", feature_subset=subset, seed=42).fit(cal_df)  # type: ignore[arg-type]
            probs = clf.predict_proba(thr_df)
            self.assertTrue(np.isfinite(probs).all())

        # Test data must never enter classifier fitting
        bad_test_df = cal_df.copy()
        bad_test_df["split"] = "test"
        with self.assertRaises(ValueError):
            FusionClassifier().fit(bad_test_df)

    def test_07_end_to_end_hybrid_inference_with_real_mobilenet_v3(self):
        base_ds = Subset(AEDictAdapter(split="validation", class_filter=None), [0, 1])
        pert_ds = PerturbedAEDataset(
            base_ds, lambda t: apply_jpeg_compression(t, quality=75), "jpeg_75"
        )
        loader = DataLoader(pert_ds, batch_size=2, shuffle=False)

        ext = MobileNetV3FeatureExtractor(
            backbone_name="mobilenet_v3_large", device="cpu", use_amp=False
        )
        hybrid = HybridAEInference(
            real_pixel_ae=ConvolutionalAutoencoder(),
            ai_pixel_ae=ConvolutionalAutoencoder(),
            real_feature_ae=FeatureAutoencoder(FeatureAEConfig(input_dim=ext.feature_dim)),
            ai_feature_ae=FeatureAutoencoder(FeatureAEConfig(input_dim=ext.feature_dim)),
            extractor=ext,
            device="cpu",
            use_amp=False,
        )
        df, perf = hybrid.score_loader(loader, default_split="validation")
        self.assertEqual(len(df), 2)
        for col in FUSION_FEATURE_COLUMNS:
            self.assertIn(col, df.columns)
        self.assertGreater(perf["seconds_per_image"], 0.0)

    def test_08_hybrid_detector_bundle_save_load_and_predict(self):
        ext = MobileNetV3FeatureExtractor(
            backbone_name="mobilenet_v3_large", device="cpu", use_amp=False
        )
        cal_df = pd.DataFrame({
            "error_pixel_real": [0.01, 0.02, 0.20, 0.25],
            "error_pixel_ai": [0.20, 0.25, 0.01, 0.02],
            "score_pixel": [-2.9, -2.5, 2.9, 2.5],
            "error_feature_real": [0.01, 0.02, 0.20, 0.25],
            "error_feature_ai": [0.20, 0.25, 0.01, 0.02],
            "score_feature": [-2.9, -2.5, 2.9, 2.5],
            "label_a": [0, 0, 1, 1],
        })
        fusion = FusionClassifier(model_type="logistic", seed=42).fit(cal_df)
        bundle = HybridDetectorBundle(
            real_pixel_ae=ConvolutionalAutoencoder(),
            ai_pixel_ae=ConvolutionalAutoencoder(),
            real_feature_ae=FeatureAutoencoder(FeatureAEConfig(input_dim=ext.feature_dim)),
            ai_feature_ae=FeatureAutoencoder(FeatureAEConfig(input_dim=ext.feature_dim)),
            extractor=ext,
            fusion_classifier=fusion,
            threshold=0.5,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            bpath = os.path.join(tmpdir, "hybrid_bundle.pt")
            bundle.save(bpath)
            loaded = HybridDetectorBundle.load(bpath, device="cpu", use_amp=False)

            ds = Subset(AEDictAdapter(split="validation", class_filter=None), [0, 1])
            imgs = torch.stack([ds[0]["image"], ds[1]["image"]], dim=0)
            out1 = bundle.predict_batch(imgs, device="cpu", use_amp=False)
            out2 = loaded.predict_batch(imgs, device="cpu", use_amp=False)
            self.assertEqual(len(out2), 2)
            self.assertIn("score_hybrid", out2.columns)
            self.assertIn("prediction", out2.columns)
            self.assertTrue(np.allclose(out1["score_hybrid"], out2["score_hybrid"], atol=1e-6))

    def test_09_generator_metadata_alignment(self):
        from src.data.loader import DefactifyDataset

        ae_val = AEDictAdapter(split="validation", class_filter=None)
        raw_val = DefactifyDataset(split="validation", include_metadata=True)
        self.assertEqual(len(ae_val), len(raw_val))
        for idx in (0, 1, 100, 1000):
            s = ae_val[idx]
            _, raw_la, raw_lb, _ = raw_val[idx]
            self.assertEqual(s["label_a"], raw_la)
            self.assertIn(raw_lb, (0, 1, 2, 3, 4, 5))


if __name__ == "__main__":
    unittest.main()
