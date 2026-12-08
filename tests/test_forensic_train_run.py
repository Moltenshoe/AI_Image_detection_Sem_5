"""Unit and Smoke Tests for the Forensics Multi-Experiment Training Runner."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.split_dataset import build_stratified_subset_indices
from src.evaluation.comparison import compare_experiments
from src.evaluation.evaluator import ModelEvaluator
from src.experiments.config import ExperimentConfig
from src.experiments.registry import build_default_registry
from src.forensics.branch_f.registry import FeatureRegistry
from src.forensics.train_run import (
    PREDICTION_COLUMNS,
    resolve_candidate_features,
    run_forensic_experiment,
    select_features_train_only,
    validate_feature_matrices,
    validate_forensic_experiment_config,
    validate_no_split_contamination,
)


def _make_synthetic_split(
    split: str,
    n_real: int,
    n_ai: int,
    n_features: int,
    seed: int = 42,
    start_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    X_real = rng.normal(loc=-0.5, scale=1.0, size=(n_real, n_features)).astype(np.float32)
    X_ai = rng.normal(loc=0.5, scale=1.0, size=(n_ai, n_features)).astype(np.float32)
    X = np.vstack([X_real, X_ai])
    y = np.concatenate([np.zeros(n_real, dtype=np.int64), np.ones(n_ai, dtype=np.int64)])

    perm = rng.permutation(len(y))
    X = np.ascontiguousarray(X[perm], dtype=np.float32)
    y = y[perm]

    n_total = len(y)
    gens = ["Real" if lbl == 0 else "SD2.1" for lbl in y]
    label_b = [0 if lbl == 0 else 1 for lbl in y]
    meta_df = pd.DataFrame(
        {
            "sample_idx": np.arange(start_idx, start_idx + n_total, dtype=np.int64),
            "image_id": [f"{split}_{i:06d}" for i in range(n_total)],
            "split": [split] * n_total,
            "label_a": y,
            "label_b": label_b,
            "generator_name": gens,
        }
    )
    return X, y, meta_df


class _FakeCatBoostClassifier:
    """Lightweight mock of catboost.CatBoostClassifier for environments without catboost."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.tree_count_ = 10
        self._p = 0.5

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "_FakeCatBoostClassifier":
        self._mean_pos = float(np.mean(X[y == 1])) if np.any(y == 1) else 0.0
        self._mean_neg = float(np.mean(X[y == 0])) if np.any(y == 0) else 0.0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = 1.0 / (1.0 + np.exp(-np.mean(X, axis=1)))
        return np.column_stack([1.0 - scores, scores])

    def get_best_score(self) -> Dict[str, Dict[str, float]]:
        return {"validation": {"Logloss": 0.45}}

    def get_best_iteration(self) -> int:
        return 9


class TestForensicTrainRun(unittest.TestCase):
    """Comprehensive tests for src/forensics/train_run.py."""

    def test_01_all_valid_feature_representations_and_budgets(self) -> None:
        expected_counts = {
            ("A",): 34,
            ("B",): 30,
            ("C_LBP",): 16,
            ("D_MFR",): 5,
            ("E",): 26,
            ("A", "B"): 64,
            ("A", "B", "E"): 90,
            ("A", "B", "C_LBP", "D_MFR"): 85,
        }
        reg = FeatureRegistry()
        for branches, count in expected_counts.items():
            names, budget, label = resolve_candidate_features(
                {"branches": list(branches)}, registry=reg
            )
            self.assertEqual(len(names), count, msg=f"Branch {branches} count mismatch")
            self.assertIsNone(budget)
            self.assertEqual(label, "+".join(branches))

        full_names, full_budget, full_label = resolve_candidate_features(
            {"budget": 111}, registry=reg
        )
        self.assertEqual(len(full_names), 111)
        self.assertEqual(full_budget, 111)
        self.assertEqual(full_label, "Full_111")

    def test_02_feature_budget_validation_rejects_oversized_budget(self) -> None:
        with self.assertRaises(ValueError):
            resolve_candidate_features({"branches": ["D_MFR"], "budget": 8})
        with self.assertRaises(ValueError):
            resolve_candidate_features({"branches": ["A"], "budget": 64})
        with self.assertRaises(ValueError):
            resolve_candidate_features({"branches": ["A"], "budget": 0})
        names, budget, _ = resolve_candidate_features({"branches": ["A"], "budget": 16})
        self.assertEqual(len(names), 34)
        self.assertEqual(budget, 16)

    def test_03_stratified_fractions_and_nested_subsets(self) -> None:
        # Verify exact counts matching 42,000 (7,000 real + 35,000 AI)
        labels_42k = [0] * 7000 + [1] * 35000
        expected = {
            0.25: (1750, 8750),
            0.5: (3500, 17500),
            0.75: (5250, 26250),
            1.0: (7000, 35000),
        }
        subsets: Dict[float, set[int]] = {}
        y_arr = np.asarray(labels_42k)
        for frac, (exp_real, exp_ai) in expected.items():
            idxs = build_stratified_subset_indices(
                labels_42k, fraction=frac, seed=42, split="train"
            )
            sub_y = y_arr[idxs]
            self.assertEqual(int(np.sum(sub_y == 0)), exp_real)
            self.assertEqual(int(np.sum(sub_y == 1)), exp_ai)
            subsets[frac] = set(idxs)

        self.assertTrue(subsets[0.25].issubset(subsets[0.5]))
        self.assertTrue(subsets[0.5].issubset(subsets[0.75]))
        self.assertTrue(subsets[0.75].issubset(subsets[1.0]))

        # Reproducibility with fixed seed
        idxs_a = build_stratified_subset_indices(labels_42k, 0.25, seed=123, split="train")
        idxs_b = build_stratified_subset_indices(labels_42k, 0.25, seed=123, split="train")
        self.assertEqual(idxs_a, idxs_b)

    def test_04_no_validation_or_test_contamination(self) -> None:
        _, _, meta_tr = _make_synthetic_split("train", 10, 20, 8)
        _, _, meta_va = _make_synthetic_split("validation", 5, 10, 8)
        validate_no_split_contamination(meta_tr, meta_va)

        bad_test = meta_va.copy()
        bad_test["split"] = "test"
        with self.assertRaises(ValueError):
            validate_no_split_contamination(meta_tr, bad_test)

        overlap_va = meta_va.copy()
        overlap_va.loc[0, "image_id"] = meta_tr.loc[0, "image_id"]
        with self.assertRaises(ValueError):
            validate_no_split_contamination(meta_tr, overlap_va)

    def test_05_nan_inf_detection_before_training(self) -> None:
        X_tr, y_tr, _ = _make_synthetic_split("train", 10, 20, 8)
        X_va, y_va, _ = _make_synthetic_split("validation", 5, 10, 8)
        names = [f"f_{i}" for i in range(8)]
        validate_feature_matrices(X_tr, y_tr, X_va, y_va, names)

        X_nan = X_tr.copy()
        X_nan[0, 2] = np.nan
        with self.assertRaises(ValueError):
            validate_feature_matrices(X_nan, y_tr, X_va, y_va, names)

        X_inf = X_va.copy()
        X_inf[1, 3] = np.inf
        with self.assertRaises(ValueError):
            validate_feature_matrices(X_tr, y_tr, X_inf, y_va, names)

    def test_06_mrmr_feature_selection_train_only(self) -> None:
        reg = FeatureRegistry()
        cand_names = [e.name for e in reg.entries if e.branch == "A"]  # 34 features
        X_tr, y_tr, _ = _make_synthetic_split("train", 30, 50, len(cand_names), seed=7)
        selected, col_idxs, fs_meta = select_features_train_only(
            X_train=X_tr,
            y_train=y_tr,
            candidate_names=cand_names,
            budget=8,
            train_fraction=0.5,
            rep_label="A",
            seed=42,
        )
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(col_idxs), 8)
        self.assertEqual(fs_meta["fit_split"], "train")
        self.assertEqual(fs_meta["method"], "mrmr_train_only")
        self.assertEqual(fs_meta["train_samples_used"], 80)

    def test_07_device_cpu_enforcement_for_tabular_models(self) -> None:
        cfg = ExperimentConfig(
            experiment_id="bad_gpu_xgb",
            pipeline="forensic",
            feature_representation={"budget": 16},
            model_architecture="xgboost",
        )
        with self.assertRaises(ValueError):
            validate_forensic_experiment_config(cfg, device="cuda")

    def test_08_catboost_missing_dependency_error(self) -> None:
        cfg = ExperimentConfig(
            experiment_id="cb_missing",
            pipeline="forensic",
            feature_representation={"budget": 8},
            model_architecture="catboost",
        )
        with patch.dict(sys.modules, {"catboost": None}):
            from src.training.models import build_model
            with self.assertRaises(ImportError):
                build_model(cfg, input_dim=8)

    def test_09_all_supported_models_smoke_resume_and_block4_compatibility(self) -> None:
        reg = FeatureRegistry()
        feat_16 = reg.feature_names[:16]
        X_tr, y_tr, meta_tr = _make_synthetic_split("train", 30, 50, 16, seed=11)
        X_va, y_va, meta_va = _make_synthetic_split("validation", 15, 25, 16, seed=22)

        def fake_load_train(cfg, candidate_names, dataset_dir, cache_dir, max_train_samples):
            return X_tr.copy(), y_tr.copy(), meta_tr.copy()

        def fake_load_val(cache_dir, resolution, max_val_samples, config, candidate_names):
            return X_va.copy(), y_va.copy(), meta_va.copy()

        def fake_eval_predict(eval_self, split, max_samples=None, num_workers=0, feature_cache_dir=None):
            if split == "validation":
                X_full, y, meta = X_va, y_va, meta_va
            else:
                X_full, y, meta = _make_synthetic_split("test", 10, 15, 16, seed=33)
            sel_names = eval_self.extra_metadata.get("feature_names", feat_16)
            col_idxs = [feat_16.index(n) for n in sel_names]
            X = X_full[:, col_idxs]
            if hasattr(eval_self.model, "predict_proba"):
                scores = eval_self.model.predict_proba(X)
            else:
                import torch
                eval_self.model.eval()
                with torch.no_grad():
                    scores = torch.sigmoid(eval_self.model(torch.from_numpy(X))).squeeze(-1).numpy()
            df = meta.copy()
            df["label_a"] = y
            df["score"] = scores.astype(np.float64)
            return df, len(sel_names)

        fake_cb_mod = types.ModuleType("catboost")
        fake_cb_mod.CatBoostClassifier = _FakeCatBoostClassifier  # type: ignore[attr-defined]

        model_specs = [
            # LightGBM removed from future runs (Phase 2); historical LightGBM
            # checkpoints stay inspectable (covered in test_registry_redesign).
            ("xgboost", "default", {"n_estimators": 20, "max_depth": 4, "max_bin": 64, "n_jobs": 4}),
            ("catboost", "default", {"iterations": 20, "depth": 4, "thread_count": 4}),
            ("logistic_regression", "default", {"c_grid": [0.1, 1.0], "max_iter": 200}),
            ("tiny_mlp", "small", {"hidden_dims": [16, 8], "dropout": 0.1}),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            exp_dirs: List[str] = []
            with patch.dict(sys.modules, {"catboost": fake_cb_mod}), \
                 patch("src.forensics.train_run._load_train_candidate_split", side_effect=fake_load_train), \
                 patch("src.forensics.train_run._load_canonical_validation_all111", side_effect=fake_load_val), \
                 patch.object(ModelEvaluator, "_predict_split", autospec=True, side_effect=fake_eval_predict):

                for arch, var, params in model_specs:
                    exp_dir = os.path.join(tmp, f"smoke_{arch}")
                    cfg = ExperimentConfig(
                        experiment_id=f"smoke_{arch}",
                        pipeline="forensic",
                        resolution=256,
                        train_fraction=0.5,
                        feature_representation={"feature_names": feat_16, "budget": 8},
                        model_architecture=arch,
                        model_variant=var,
                        model_params=params,
                        batch_size=16,
                        max_epochs=2,
                        use_amp=False,
                        output_dir=exp_dir,
                    )
                    res = run_forensic_experiment(cfg, resume=False, device="cpu", threads=4)
                    self.assertEqual(res["status"], "completed")
                    self.assertEqual(res["feature_count"], 8)
                    exp_dirs.append(exp_dir)

                    # Verify required files exist
                    for req in (
                        "config.json",
                        "checkpoints/best_checkpoint.pt",
                        "training_history.json",
                        "selected_features.json",
                        "feature_selection_metadata.json",
                        "validation_results.json",
                        "validation_predictions.parquet",
                        "experiment_metadata.json",
                        "train.log",
                    ):
                        self.assertTrue(os.path.isfile(os.path.join(exp_dir, req)), msg=f"Missing {req} for {arch}")

                    # Verify prediction schema
                    import pyarrow.parquet as pq
                    pred_df = pq.read_table(os.path.join(exp_dir, "validation_predictions.parquet")).to_pandas()
                    self.assertEqual(tuple(pred_df.columns), PREDICTION_COLUMNS)
                    self.assertEqual(len(pred_df), len(y_va))
                    self.assertTrue(np.all(np.isfinite(pred_df["raw_score"])))

                    # Verify test was NOT evaluated automatically
                    self.assertFalse(os.path.isfile(os.path.join(exp_dir, "test_results.json")))

                    # Verify resume skips completed experiment without overwriting
                    res_resume = run_forensic_experiment(cfg, resume=True, device="cpu", threads=4)
                    self.assertEqual(res_resume["status"], "skipped_completed")

                    # Verify accidental overwrite is blocked when resume=False & overwrite=False
                    with self.assertRaises(FileExistsError):
                        run_forensic_experiment(cfg, resume=False, overwrite=False, device="cpu", threads=4)

                    # Verify explicit Block 4 test evaluation works using frozen validation threshold
                    ev = ModelEvaluator(exp_dir, device="cpu")
                    test_res = ev.evaluate_test()
                    with open(os.path.join(exp_dir, "validation_results.json"), "r", encoding="utf-8") as f:
                        val_res = json.load(f)
                    self.assertEqual(test_res["frozen_threshold"], val_res["frozen_threshold"])

            # Verify Block 4 comparison works across all 5 models
            comp = compare_experiments(exp_dirs, out_dir=os.path.join(tmp, "comparison"), pipeline_filter=["forensic"])
            self.assertEqual(comp["num_experiments"], 4)

    def test_10_failure_recovery_does_not_corrupt_completed_experiment(self) -> None:
        reg = FeatureRegistry()
        feat_8 = reg.feature_names[:8]
        X_tr, y_tr, meta_tr = _make_synthetic_split("train", 20, 30, 8, seed=1)
        X_va, y_va, meta_va = _make_synthetic_split("validation", 10, 15, 8, seed=2)

        with tempfile.TemporaryDirectory() as tmp:
            good_dir = os.path.join(tmp, "good_exp")
            bad_dir = os.path.join(tmp, "bad_exp")

            good_cfg = ExperimentConfig(
                experiment_id="good_exp",
                pipeline="forensic",
                feature_representation={"feature_names": feat_8},
                model_architecture="logistic_regression",
                model_variant="default",
                model_params={"c_grid": [1.0], "max_iter": 100},
                output_dir=good_dir,
            )
            bad_cfg = ExperimentConfig(
                experiment_id="bad_exp",
                pipeline="forensic",
                feature_representation={"feature_names": feat_8},
                model_architecture="xgboost",
                model_variant="default",
                output_dir=bad_dir,
            )

            with patch("src.forensics.train_run._load_train_candidate_split", return_value=(X_tr, y_tr, meta_tr)), \
                 patch("src.forensics.train_run._load_canonical_validation_all111", return_value=(X_va, y_va, meta_va)), \
                 patch.object(ModelEvaluator, "_predict_split", autospec=True, return_value=(meta_va.assign(score=0.5), 8)):
                res = run_forensic_experiment(good_cfg, device="cpu")
                self.assertEqual(res["status"], "completed")

            # Inject NaN for bad_exp -> must fail cleanly without touching good_exp
            X_bad = X_tr.copy()
            X_bad[0, 0] = np.nan
            with patch("src.forensics.train_run._load_train_candidate_split", return_value=(X_bad, y_tr, meta_tr)), \
                 patch("src.forensics.train_run._load_canonical_validation_all111", return_value=(X_va, y_va, meta_va)):
                with self.assertRaises(ValueError):
                    run_forensic_experiment(bad_cfg, device="cpu")

            with open(os.path.join(bad_dir, "experiment_metadata.json"), "r", encoding="utf-8") as f:
                bad_meta = json.load(f)
            self.assertEqual(bad_meta["status"], "failed")

            with open(os.path.join(good_dir, "experiment_metadata.json"), "r", encoding="utf-8") as f:
                good_meta = json.load(f)
            self.assertEqual(good_meta["status"], "completed")


if __name__ == "__main__":
    unittest.main()
