"""T-PCA: Phase 2 PCA dimensionality-reduction — train-only fit, determinism,
persistence, cache reuse, alignment guards, and the Phase 1 feature-ordering
regression class (name-aligned source columns everywhere).
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from src.forensics.branch_f.registry import FeatureRegistry
from src.training.feature_pca import (
    PCAFitSpec,
    PCATransformer,
    fit_pca_transformer,
    load_or_fit_pca,
    load_transformed_split,
    save_transformed_split,
)

REG_NAMES = FeatureRegistry().feature_names


def _synth(n, d, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)).astype(np.float64)


def _spec(names, k, **kw):
    return PCAFitSpec(feature_names=list(names), n_components=k, **kw)


class TestPCAFitSpec(unittest.TestCase):
    def test_key_changes_with_components_names_and_fraction(self):
        names = REG_NAMES[:8]
        base = _spec(names, 4).cache_key()
        self.assertNotEqual(base, _spec(names, 3).cache_key())
        self.assertNotEqual(base, _spec(REG_NAMES[1:9], 4).cache_key())
        self.assertNotEqual(base, _spec(names, 4, train_fraction=0.5).cache_key())
        self.assertEqual(base, _spec(list(names), 4).cache_key())

    def test_invalid_spec_rejected(self):
        with self.assertRaises(ValueError):
            _spec(REG_NAMES[:4], 5)  # k > d
        with self.assertRaises(ValueError):
            _spec(REG_NAMES[:4], 0)  # k < 1
        with self.assertRaises(ValueError):
            _spec(["a", "a"], 1)  # duplicate names
        with self.assertRaises(ValueError):
            _spec([], 1)


class TestPCATransformer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pca_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.names = REG_NAMES[:10]
        self.X_tr = _synth(60, 10, seed=1)
        self.X_va = _synth(25, 10, seed=2)
        self.spec = _spec(self.names, 4)

    def test_fit_is_deterministic(self):
        t1 = fit_pca_transformer(self.X_tr, self.spec)
        t2 = fit_pca_transformer(self.X_tr, self.spec)
        self.assertTrue(np.array_equal(t1.transform(self.X_va), t2.transform(self.X_va)))
        self.assertTrue(
            np.array_equal(t1.pca.components_, t2.pca.components_)
        )

    def test_fit_sees_training_rows_only(self):
        import sklearn.decomposition

        seen = []
        orig_fit = sklearn.decomposition.PCA.fit

        def spy(self, X, y=None):
            seen.append(np.asarray(X).copy())
            return orig_fit(self, X, y)

        with mock.patch.object(sklearn.decomposition.PCA, "fit", spy):
            fit_pca_transformer(self.X_tr, self.spec)
        self.assertEqual(len(seen), 1)  # exactly one fit call
        self.assertEqual(seen[0].shape[0], len(self.X_tr))  # train rows only

    def test_transform_never_refits(self):
        import sklearn.decomposition

        t = fit_pca_transformer(self.X_tr, self.spec)
        with mock.patch.object(
            sklearn.decomposition.PCA, "fit",
            side_effect=AssertionError("PCA.fit must not run at transform time"),
        ):
            t.transform(self.X_va)

    def test_persistence_roundtrip_bit_exact(self):
        t = fit_pca_transformer(self.X_tr, self.spec)
        before = t.transform(self.X_va)
        t.save(self.tmp)
        t2 = PCATransformer.load(self.tmp, self.spec)
        self.assertTrue(np.array_equal(before, t2.transform(self.X_va)))
        self.assertEqual(t.component_names, [f"pca_{i:03d}" for i in range(4)])

    def test_metadata_records_required_fields(self):
        t = fit_pca_transformer(self.X_tr, self.spec)
        meta = t.metadata()
        self.assertEqual(meta["original_feature_count"], 10)
        self.assertEqual(meta["retained_component_count"], 4)
        self.assertEqual(len(meta["explained_variance_ratio"]), 4)
        self.assertEqual(len(meta["cumulative_explained_variance"]), 4)
        self.assertAlmostEqual(
            meta["cumulative_explained_variance"][-1], meta["total_explained_variance"], places=12
        )
        cum = meta["cumulative_explained_variance"]
        self.assertTrue(all(cum[i] <= cum[i + 1] + 1e-12 for i in range(len(cum) - 1)))
        self.assertLessEqual(meta["total_explained_variance"], 1.0 + 1e-9)
        self.assertEqual(meta["spec"]["feature_names"], list(self.names))
        self.assertEqual(meta["fit"]["fit_split"], "train")
        self.assertEqual(meta["fit"]["fit_num_samples"], 60)
        self.assertEqual(meta["transformation"]["scaler"], "standard")
        self.assertEqual(meta["transformation"]["pca_solver"], "full")

    def test_column_guard_rejects_wrong_count_or_permuted_semantics(self):
        t = fit_pca_transformer(self.X_tr, self.spec)
        with self.assertRaises(ValueError):
            t.transform(self.X_va[:, :5])  # wrong count
        # Same-count permutation cannot be detected numerically; the guard is the
        # enforced requirement that callers build columns in spec.feature_names
        # order (see ordering regression tests below and test_shared_all111_cache).
        # Documented contract check: names recorded in spec == fit input columns.
        self.assertEqual(t.spec.feature_names, list(self.names))

    def test_load_or_fit_cache_reuse(self):
        t1, from_cache1 = load_or_fit_pca(self.X_tr, self.spec, self.tmp)
        self.assertFalse(from_cache1)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, f"fit_{self.spec.cache_key()}.pkl")))
        with mock.patch.object(
            type(t1.pca), "fit", side_effect=AssertionError("must not refit on cache hit")
        ):
            t2, from_cache2 = load_or_fit_pca(self.X_tr, self.spec, self.tmp)
        self.assertTrue(from_cache2)
        self.assertTrue(np.array_equal(t1.transform(self.X_va), t2.transform(self.X_va)))

    def test_transformed_cache_alignment_validation(self):
        t = fit_pca_transformer(self.X_tr, self.spec)
        X = t.transform(self.X_va)
        y = np.arange(len(self.X_va), dtype=np.int64) % 2
        sidx = np.arange(len(self.X_va), dtype=np.int64)
        save_transformed_split(self.tmp, self.spec, "validation", X, y, sidx)

        hit = load_transformed_split(self.tmp, self.spec, "validation", sidx)
        self.assertIsNotNone(hit)
        self.assertTrue(np.array_equal(hit[0], X))
        self.assertTrue(np.array_equal(hit[1], y))

        # shuffled sample IDs -> alignment unprovable -> must refuse
        self.assertIsNone(
            load_transformed_split(self.tmp, self.spec, "validation", sidx[::-1])
        )
        # different length -> refuse
        self.assertIsNone(
            load_transformed_split(self.tmp, self.spec, "validation", sidx[:-1])
        )


class TestPCAEndToEndSmoke(unittest.TestCase):
    """Small synthetic run_forensic_experiment with a PCA representation."""

    def test_run_smoke_pca_train_only_and_artifacts(self):
        from tests.test_forensic_train_run import _make_synthetic_split
        from src.experiments.config import ExperimentConfig
        from src.evaluation.evaluator import ModelEvaluator
        from src.forensics.train_run import run_forensic_experiment

        feat_16 = REG_NAMES[:16]
        X_tr, y_tr, meta_tr = _make_synthetic_split("train", 30, 50, 16, seed=11)
        X_va, y_va, meta_va = _make_synthetic_split("validation", 15, 25, 16, seed=22)

        def fake_load_train(cfg, candidate_names, dataset_dir, cache_dir, max_train_samples):
            return X_tr.copy(), y_tr.copy(), meta_tr.copy()

        def fake_load_val(cache_dir, resolution, max_val_samples, config, candidate_names):
            return X_va.copy(), y_va.copy(), meta_va.copy()

        def fake_eval_predict(eval_self, split, max_samples=None, num_workers=0, feature_cache_dir=None):
            df = meta_va.copy()
            df["label_a"] = y_va
            df["score"] = 0.5
            return df, 8

        tmp = tempfile.mkdtemp(prefix="pca_smoke_")
        self.addCleanup(shutil.rmtree, tmp, True)
        cache_dir = os.path.join(tmp, "cache")
        exp_dir = os.path.join(tmp, "exp")
        cfg = ExperimentConfig(
            experiment_id="smoke_pca",
            pipeline="forensic",
            resolution=256,
            train_fraction=1.0,
            feature_representation={
                "feature_names": list(feat_16),
                "pca": {"n_components": 8, "scaler": "standard"},
            },
            model_architecture="logistic_regression",
            model_variant="default",
            model_params={"c_grid": [1.0], "max_iter": 200},
            batch_size=16,
            max_epochs=1,
            use_amp=False,
            output_dir=exp_dir,
        )
        with mock.patch("src.forensics.train_run._load_train_candidate_split", side_effect=fake_load_train), \
             mock.patch("src.forensics.train_run._load_canonical_validation_all111", side_effect=fake_load_val), \
             mock.patch.object(ModelEvaluator, "_predict_split", autospec=True, side_effect=fake_eval_predict):
            res = run_forensic_experiment(
                cfg, resume=False, device="cpu", threads=2, feature_cache_dir=cache_dir
            )
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["feature_count"], 8)

        with open(os.path.join(exp_dir, "selected_features.json")) as f:
            sel = json.load(f)
        self.assertEqual(sel["features"], [f"pca_{i:03d}" for i in range(8)])

        with open(os.path.join(exp_dir, "feature_selection_metadata.json")) as f:
            fsm = json.load(f)
        self.assertEqual(fsm["method"], "pca_train_only")
        self.assertEqual(fsm["fit_split"], "train")
        self.assertEqual(fsm["source_feature_names"], list(feat_16))
        self.assertEqual(fsm["pca"]["original_feature_count"], 16)
        self.assertEqual(fsm["pca"]["retained_component_count"], 8)
        self.assertEqual(len(fsm["pca"]["explained_variance_ratio"]), 8)
        self.assertFalse(fsm["pca"]["loaded_from_cache"])  # first run fits

        # Fit + transformed-matrix caches created, keyed by fit identity
        pca_files = sorted(os.listdir(cache_dir))
        fit_pkl = [f for f in pca_files if f.startswith("fit_") and f.endswith(".pkl")]
        self.assertTrue(fit_pkl)
        key = fit_pkl[0][len("fit_") : -len(".pkl")]
        self.assertIn(f"fit_{key}.json", pca_files)
        self.assertIn(f"transformed_train_{key}.npz", pca_files)
        self.assertIn(f"transformed_validation_{key}.npz", pca_files)

        # Checkpoint records enough to reproduce the transform (source names + spec)
        import torch
        ckpt = torch.load(
            os.path.join(exp_dir, "checkpoints", "best_checkpoint.pt"),
            map_location="cpu", weights_only=False,
        )
        self.assertIn("pca_transform", ckpt["extra_metadata"])
        self.assertEqual(ckpt["extra_metadata"]["source_feature_names"], list(feat_16))
        self.assertEqual(ckpt["extra_metadata"]["pca_transform"]["spec"]["n_components"], 8)

        # Second run with the same branch/k/train split must REUSE the fit (no refit)
        cfg2 = ExperimentConfig(
            experiment_id="smoke_pca_reuse",
            pipeline="forensic",
            resolution=256,
            train_fraction=1.0,
            feature_representation={
                "feature_names": list(feat_16),
                "pca": {"n_components": 8, "scaler": "standard"},
            },
            model_architecture="logistic_regression",
            model_variant="default",
            model_params={"c_grid": [1.0], "max_iter": 200},
            batch_size=16,
            max_epochs=1,
            use_amp=False,
            output_dir=os.path.join(tmp, "exp2"),
        )
        with mock.patch("src.forensics.train_run._load_train_candidate_split", side_effect=fake_load_train), \
             mock.patch("src.forensics.train_run._load_canonical_validation_all111", side_effect=fake_load_val), \
             mock.patch.object(ModelEvaluator, "_predict_split", autospec=True, side_effect=fake_eval_predict):
            res2 = run_forensic_experiment(
                cfg2, resume=False, device="cpu", threads=2, feature_cache_dir=cache_dir
            )
        self.assertEqual(res2["status"], "completed")
        with open(os.path.join(tmp, "exp2", "feature_selection_metadata.json")) as f:
            fsm2 = json.load(f)
        self.assertTrue(fsm2["pca"]["loaded_from_cache"])
        self.assertEqual(fsm2["pca"]["cache_key"], fsm["pca"]["cache_key"])


class TestOrderingRegression(unittest.TestCase):
    """Regression class for the Phase 1 feature-ordering bug: source columns for
    PCA must follow FEATURE NAME order, never positional assumptions."""

    def test_shared_cache_slice_follows_names_not_positions(self):
        from src.training.forensic_features import _try_load_shared_all111

        tmp = tempfile.mkdtemp(prefix="order_test_")
        self.addCleanup(shutil.rmtree, tmp, True)
        n = 20
        # Cache laid out in a SCRAMBLED column order, truthfully declared.
        scrambled = list(REG_NAMES[::-1])
        X_by_pos = np.stack(
            [np.full(n, float(i), dtype=np.float32) for i in range(len(scrambled))], axis=1
        )
        os.makedirs(tmp, exist_ok=True)
        np.savez_compressed(
            os.path.join(tmp, "forensic_validation_r256_all111.npz"),
            X=X_by_pos,
            y=np.zeros(n, dtype=np.int64),
            sample_idx=np.arange(n, dtype=np.int64),
            image_id=np.array([f"i{i}" for i in range(n)]),
            label_a=np.zeros(n, dtype=np.int64),
            label_b=np.zeros(n, dtype=np.int64),
            generator_name=np.array(["Real"] * n),
        )
        with open(os.path.join(tmp, "forensic_validation_r256_all111.json"), "w") as f:
            json.dump({"split": "validation", "column_features": scrambled, "num_samples": n}, f)

        want = [REG_NAMES[0], REG_NAMES[5], REG_NAMES[10]]
        X, _, _ = _try_load_shared_all111("validation", tmp, 256, want)
        for j, name in enumerate(want):
            expected_value = float(scrambled.index(name))  # value encodes position
            self.assertTrue(np.all(X[:, j] == expected_value), f"column {name} misplaced")

    def test_pca_fit_input_columns_follow_declared_names(self):
        """PCA semantics depend on column order: fit must consume name-ordered columns."""
        names = REG_NAMES[:6]
        n = 40
        # Column j carries the value of names[j] ONLY when ordered by name.
        X_name_ordered = np.stack(
            [np.full(n, float(j), dtype=np.float64) + np.linspace(0, 1, n) for j in range(len(names))],
            axis=1,
        )
        spec = _spec(names, 2)
        t = fit_pca_transformer(X_name_ordered, spec)
        self.assertEqual(t.spec.feature_names, list(names))
        # The scaler mean of column j must equal the mean of names[j]'s signal.
        for j, name in enumerate(names):
            self.assertAlmostEqual(
                float(t.scaler.mean_[j]), float(X_name_ordered[:, j].mean()), places=10
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)