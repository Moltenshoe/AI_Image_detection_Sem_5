"""T-B: shared all-111 forensic feature cache — slicing correctness + no re-extraction.

Regression pin for the verified 2026-12-06 defect: `forensic_validation_r256_all111.npz`
stores columns in selected_features_111.json (manifest) order while its JSON
claimed registry order, so name-based slicing permuted validation features.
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
from src.training.forensic_features import (
    _try_load_shared_all111,
    load_or_extract_forensic_split,
    resolve_forensic_feature_names,
)

try:
    from src.forensics.train_run import _load_canonical_validation_all111
except Exception:  # pragma: no cover
    _load_canonical_validation_all111 = None

REGISTRY_NAMES = FeatureRegistry().feature_names
MANIFEST_NAMES = resolve_forensic_feature_names({"budget": 111})


def _fake_full_matrix(n=20):
    """X[:, j] encodes column identity j so slicing mistakes are detectable."""
    return (np.arange(len(REGISTRY_NAMES), dtype=np.float32) * 1000.0)[None, :] + np.arange(
        n, dtype=np.float32
    )[:, None]


def _fake_meta(n=20, split="validation"):
    return pd.DataFrame(
        {
            "sample_idx": np.arange(n, dtype=np.int64),
            "image_id": [f"img_{i:05d}" for i in range(n)],
            "label_a": [i % 2 for i in range(n)],
            "label_b": [i % 2 for i in range(n)],
            "generator_name": ["Real" if i % 2 == 0 else "SDXL" for i in range(n)],
            "split": split,
        }
    )


def _write_shared(cache_dir, split, X_by_col_order, col_order, meta):
    os.makedirs(cache_dir, exist_ok=True)
    stem = f"forensic_{split}_r256_all111"
    np.savez_compressed(
        os.path.join(cache_dir, f"{stem}.npz"),
        X=X_by_col_order,
        y=meta["label_a"].to_numpy(dtype=np.int64),
        sample_idx=meta["sample_idx"].to_numpy(dtype=np.int64),
        image_id=meta["image_id"].to_numpy(dtype=str),
        label_a=meta["label_a"].to_numpy(dtype=np.int64),
        label_b=meta["label_b"].to_numpy(dtype=np.int64),
        generator_name=meta["generator_name"].to_numpy(dtype=str),
    )
    return os.path.join(cache_dir, f"{stem}.json")


class TestSharedAll111Cache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="all111_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.meta = _fake_meta()
        self.X_true = _fake_full_matrix()  # columns in REGISTRY order (ground truth layout)

    def test_legacy_mislabeled_cache_reads_correct_manifest_order(self):
        """Legacy file: data in MANIFEST order, JSON wrongly claims registry order."""
        man_idx = {n: i for i, n in enumerate(MANIFEST_NAMES)}
        X_manifest_layout = self.X_true[:, [REGISTRY_NAMES.index(n) for n in MANIFEST_NAMES]]
        jpath = _write_shared(self.tmp, "validation", X_manifest_layout, MANIFEST_NAMES, self.meta)
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(
                {  # legacy mislabel: claims registry order
                    "split": "validation",
                    "resolution": 256,
                    "feature_names": list(REGISTRY_NAMES),
                    "num_samples": len(self.meta),
                },
                f,
            )
        cand = [MANIFEST_NAMES[5], MANIFEST_NAMES[40], MANIFEST_NAMES[100]]
        X, y, meta = _try_load_shared_all111("validation", self.tmp, 256, cand)
        expect = self.X_true[:, [REGISTRY_NAMES.index(n) for n in cand]]
        self.assertTrue(np.array_equal(X, expect))

    def test_new_cache_with_column_features_key(self):
        jpath = _write_shared(self.tmp, "validation", self.X_true, REGISTRY_NAMES, self.meta)
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "split": "validation",
                    "resolution": 256,
                    "column_features": list(REGISTRY_NAMES),
                    "num_samples": len(self.meta),
                },
                f,
            )
        cand = [REGISTRY_NAMES[3], REGISTRY_NAMES[77]]
        X, _, _ = _try_load_shared_all111("validation", self.tmp, 256, cand)
        expect = self.X_true[:, [REGISTRY_NAMES.index(n) for n in cand]]
        self.assertTrue(np.array_equal(X, expect))

    def test_unknown_name_falls_through(self):
        jpath = _write_shared(self.tmp, "validation", self.X_true, REGISTRY_NAMES, self.meta)
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump({"split": "validation", "column_features": list(REGISTRY_NAMES),
                       "num_samples": len(self.meta)}, f)
        self.assertIsNone(_try_load_shared_all111("validation", self.tmp, 256, ["nonexistent_feat"]))

    def test_load_or_extract_uses_shared_cache_without_extraction(self):
        jpath = _write_shared(self.tmp, "validation", self.X_true, REGISTRY_NAMES, self.meta)
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(
                {"split": "validation", "column_features": list(REGISTRY_NAMES),
                 "num_samples": len(self.meta)},
                f,
            )
        cand = [REGISTRY_NAMES[10], REGISTRY_NAMES[20], REGISTRY_NAMES[30]]

        class _Boom:
            def __init__(self, *a, **k):
                raise AssertionError("extraction must not run when shared cache hits")

        from src.experiments.config import ExperimentConfig

        cfg = ExperimentConfig(
            experiment_id="t", pipeline="forensic", resolution=256, train_fraction=1.0,
            feature_representation={"feature_names": cand}, model_architecture="lightgbm",
        )
        with mock.patch("src.training.forensic_features.SplitImageDataset", _Boom), mock.patch(
            "src.training.forensic_features.ForensicPipeline", _Boom
        ):
            X, y, meta, names = load_or_extract_forensic_split(
                "validation", cfg, cache_dir=self.tmp
            )
        self.assertEqual(names, cand)
        expect = self.X_true[:, [REGISTRY_NAMES.index(n) for n in cand]]
        self.assertTrue(np.array_equal(X, expect))

    def test_extraction_populates_shared_cache_and_reuses_it(self):
        n = 6
        meta_rows = [
            {"sample_idx": i, "image_id": f"img_{i}", "label_a": i % 2, "label_b": i % 2,
             "generator_name": "Real", "split": "test"}
            for i in range(n)
        ]

        class _FakeDS:
            def __init__(self, *a, **k):
                self.rows = meta_rows

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, idx):
                return None, self.rows[idx]["label_a"], self.rows[idx]

        class _FakePipe:
            def __init__(self, *a, **k):
                pass

            def extract(self, _img):
                return {name: float(i) for i, name in enumerate(REGISTRY_NAMES)}

        from src.experiments.config import ExperimentConfig

        cand = [REGISTRY_NAMES[0], REGISTRY_NAMES[5]]
        cfg = ExperimentConfig(
            experiment_id="t", pipeline="forensic", resolution=256, train_fraction=1.0,
            feature_representation={"feature_names": cand}, model_architecture="lightgbm",
        )
        with mock.patch("src.training.forensic_features.SplitImageDataset", _FakeDS), mock.patch(
            "src.training.forensic_features.ForensicPipeline", _FakePipe
        ):
            X1, _, _, _ = load_or_extract_forensic_split("test", cfg, cache_dir=self.tmp)

        shared_json = os.path.join(self.tmp, "forensic_test_r256_all111.json")
        self.assertTrue(os.path.isfile(shared_json))
        with open(shared_json) as f:
            meta = json.load(f)
        self.assertEqual(meta["column_features"], list(REGISTRY_NAMES))

        # Second call must be served from the shared cache with NO extraction at all.
        class _Boom:
            def __init__(self, *a, **k):
                raise AssertionError("extraction must not run on shared-cache hit")

        with mock.patch("src.training.forensic_features.SplitImageDataset", _Boom), mock.patch(
            "src.training.forensic_features.ForensicPipeline", _Boom
        ):
            X2, _, _, _ = load_or_extract_forensic_split("test", cfg, cache_dir=self.tmp)
        self.assertTrue(np.array_equal(X1, X2))
        # fake extractor returns the feature's registry index as its value
        self.assertTrue(np.array_equal(X1[:, 0], np.full(n, 0.0, dtype=np.float32)))
        self.assertTrue(np.array_equal(X1[:, 1], np.full(n, 5.0, dtype=np.float32)))


@unittest.skipIf(
    not os.path.isfile(
        os.path.join(
            os.path.dirname(__file__), "..", "outputs", "feature_cache",
            "forensic_validation_r256_all111.npz",
        )
    ),
    "project feature caches not available",
)
class TestRealCacheRegression(unittest.TestCase):
    def test_shared_cache_matches_independently_extracted_subset_caches(self):
        root = os.path.join(os.path.dirname(__file__), "..", "outputs", "feature_cache")
        checked = 0
        for fname in sorted(os.listdir(root)):
            if not fname.endswith(".json") or "all111" in fname:
                continue
            with open(os.path.join(root, fname)) as f:
                m = json.load(f)
            names = m.get("feature_names")
            if not names:
                continue
            sub = np.load(os.path.join(root, fname.replace(".json", ".npz")), allow_pickle=False)
            X, y, _ = _try_load_shared_all111("validation", root, 256, names)
            self.assertTrue(np.array_equal(X, sub["X"], equal_nan=True), fname)
            self.assertTrue(np.array_equal(y, sub["y"]), fname)
            checked += 1
        self.assertGreater(checked, 0)

    @unittest.skipIf(_load_canonical_validation_all111 is None, "train_run import failed")
    def test_canonical_loader_returns_semantically_correct_columns(self):
        root = os.path.join(os.path.dirname(__file__), "..", "outputs", "feature_cache")
        cand = [MANIFEST_NAMES[5], MANIFEST_NAMES[40], MANIFEST_NAMES[100]]
        from src.experiments.config import ExperimentConfig

        cfg = ExperimentConfig(
            experiment_id="t", pipeline="forensic", resolution=256, train_fraction=1.0,
            feature_representation={"budget": 111}, model_architecture="lightgbm",
        )
        X, y, meta = _load_canonical_validation_all111(root, 256, None, cfg, cand)
        z = np.load(os.path.join(root, "forensic_validation_r256_all111.npz"), allow_pickle=False)
        expect = z["X"][:, [MANIFEST_NAMES.index(n) for n in cand]]
        self.assertTrue(np.array_equal(X, expect, equal_nan=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)