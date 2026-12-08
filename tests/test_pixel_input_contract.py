"""Pixel-only input contract tests (Phase: pixel-only enforcement).

Covers the eight required areas:
  1. Metadata changes do not change model inputs when decoded RGB pixels are identical.
  2. Different filenames and file paths do not change model inputs.
  3. Original dimensions and file size are not passed into feature matrices.
  4. Generator names and image IDs are excluded from predictive inputs.
  5. Forensics, RGB, and AE all satisfy the pixel-only input contract.
  6. Branch E does not access encoded-file metadata.
  7. Sample IDs, labels, and split alignment remain correct.
  8. Cache invalidation works when feature definitions change.

All fixtures are small and synthetic; no dataset extraction or training runs.
"""
from __future__ import annotations

import ast
import inspect
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.pixel_input_contract import (
    PixelOnlyContractError,
    assert_pixel_only_feature_names,
    assert_pixel_only_matrix,
    feature_schema_fingerprint,
    is_non_pixel_name,
    verify_cache_schema,
    verify_canonical_preprocessing,
)
from src.forensics.dataset import ForensicDataset
from src.forensics.branch_f.registry import FeatureRegistry

METADATA_COLUMNS = ForensicDataset.METADATA_COLUMNS
REGISTRY_NAMES = FeatureRegistry().feature_names


def _make_forensic_parquet(path: str, feature_rows, metadata_rows) -> None:
    """Write a tiny features.parquet: 11 metadata columns + 2 registry features."""
    cols = {c: [m[c] for m in metadata_rows] for c in METADATA_COLUMNS}
    cols["fft_low_freq_ratio"] = [r[0] for r in feature_rows]
    cols["mfr_std"] = [r[1] for r in feature_rows]
    pq.write_table(pa.table(cols), path)


def _meta_row(i: int, caption: str, generator: str, src_path: str, src_file: str) -> dict:
    return {
        "image_id": f"train_{i:06d}",
        "sample_idx": i,
        "split": "train",
        "source_path": src_path,
        "source_file": src_file,
        "source_row_group": 0,
        "source_row": i,
        "label_a": i % 2,
        "label_b": i % 6,
        "generator_name": generator,
        "caption": caption,
    }


def _make_block1_parquet(path: str, images, labels) -> None:
    """Write a Block 1 part-*.parquet: exactly image_rgb + label_a."""
    pq.write_table(
        pa.table({
            "image_rgb": [img.tobytes() for img in images],
            "label_a": pa.array(labels, type=pa.int32()),
        }),
        path,
    )


class TestContractGuards(unittest.TestCase):
    """Areas 3 & 4: metadata names are rejected as model features."""

    def test_rejects_original_dimensions_and_file_size(self):
        for name in ["width", "height", "original_width", "original_height",
                     "aspect_ratio", "aspect", "resolution", "pixels",
                     "file_size", "byte_len", "bytes", "n_bytes"]:
            self.assertTrue(is_non_pixel_name(name), name)
            with self.assertRaises(PixelOnlyContractError):
                assert_pixel_only_feature_names([name])

    def test_rejects_identifiers_and_generator_names(self):
        for name in ["generator_name", "generator", "image_id", "sample_idx",
                     "caption", "label_b", "label_a", "split", "source_path",
                     "source_file", "source_row", "filename", "exif", "gps",
                     "timestamp", "camera_make", "q0_sum", "quantization_table"]:
            self.assertTrue(is_non_pixel_name(name), name)
            with self.assertRaises(PixelOnlyContractError):
                assert_pixel_only_feature_names([name], context=name)

    def test_accepts_all_registry_and_fusion_feature_names(self):
        assert_pixel_only_feature_names(REGISTRY_NAMES, context="registry")
        fusion_cols = ["error_pixel_real", "error_pixel_ai", "score_pixel",
                       "error_feature_real", "error_feature_ai", "score_feature"]
        assert_pixel_only_feature_names(fusion_cols, context="fusion")

    def test_matrix_guard_checks_count(self):
        X = np.zeros((3, 2), dtype=np.float32)
        with self.assertRaises(PixelOnlyContractError):
            assert_pixel_only_matrix(X, ["fft_low_freq_ratio"])  # count mismatch
        with self.assertRaises(PixelOnlyContractError):
            assert_pixel_only_matrix(X, ["fft_low_freq_ratio", "width"])  # metadata


class TestForensicMetadataInvariance(unittest.TestCase):
    """Areas 1, 2, 4: forensic features depend on pixels only, never metadata."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_features_invariant_to_metadata_changes(self):
        feats = [(0.25, 1.5), (0.75, 2.5)]
        m_a = [_meta_row(0, "caption A", "SDXL", "image_0.jpg", "train-0.parquet"),
               _meta_row(1, "caption B", "Midjourney", "image_1.jpg", "train-0.parquet")]
        m_b = [_meta_row(0, "totally different caption", "Real", "other_9.png", "z.parquet"),
               _meta_row(1, "another caption", "SD3", "other_8.png", "z.parquet")]
        dir_a, dir_b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(dir_a); os.makedirs(dir_b)
        _make_forensic_parquet(os.path.join(dir_a, "features.parquet"), feats, m_a)
        _make_forensic_parquet(os.path.join(dir_b, "features.parquet"), feats, m_b)
        Xa = ForensicDataset(dataset_dir=dir_a,
                             feature_names=["fft_low_freq_ratio", "mfr_std"]).get_features()
        Xb = ForensicDataset(dataset_dir=dir_b,
                             feature_names=["fft_low_freq_ratio", "mfr_std"]).get_features()
        np.testing.assert_array_equal(Xa, Xb)

    def test_features_invariant_to_filenames_and_paths(self):
        feats = [(0.5, 3.0)]
        m1 = [_meta_row(0, "c", "SD2.1", "/data/real/one.jpg", "train-00000-of-00007.parquet")]
        m2 = [_meta_row(0, "c", "SD2.1", "/completely/other/path/two.png", "test-00007-of-00008.parquet")]
        d1, d2 = os.path.join(self.dir, "d1"), os.path.join(self.dir, "d2")
        os.makedirs(d1); os.makedirs(d2)
        _make_forensic_parquet(os.path.join(d1, "features.parquet"), feats, m1)
        _make_forensic_parquet(os.path.join(d2, "features.parquet"), feats, m2)
        X1 = ForensicDataset(dataset_dir=d1, feature_names=["mfr_std"]).get_features()
        X2 = ForensicDataset(dataset_dir=d2, feature_names=["mfr_std"]).get_features()
        np.testing.assert_array_equal(X1, X2)

    def test_metadata_columns_never_in_feature_matrix(self):
        feats = [(0.25, 1.5)]
        meta = [_meta_row(0, "c", "SDXL", "p.jpg", "f.parquet")]
        d = os.path.join(self.dir, "m")
        os.makedirs(d)
        _make_forensic_parquet(os.path.join(d, "features.parquet"), feats, meta)
        ds = ForensicDataset(dataset_dir=d, feature_names=["fft_low_freq_ratio", "mfr_std"])
        feature_cols = set(ds._features_df.columns)
        self.assertTrue(feature_cols.isdisjoint(set(METADATA_COLUMNS)))
        self.assertTrue(feature_cols.isdisjoint({"width", "height", "byte_len"}))
        # metadata names cannot be requested as features
        for bad in ["width", "generator_name", "image_id", "caption"]:
            with self.assertRaises((PixelOnlyContractError, KeyError)):
                ForensicDataset(dataset_dir=d, feature_names=[bad])


class TestRGBPixelOnly(unittest.TestCase):
    """Area 5 (RGB): model input is the canonical pixel tensor only."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        self.img = img
        # identical pixels, different labels/ids => tensors must be identical
        _make_block1_parquet(os.path.join(self.dir, "part-00000.parquet"),
                             [img, img.copy()], [0, 1])

    def tearDown(self):
        self._tmp.cleanup()

    def test_block1_schema_is_pixels_and_label_only(self):
        schema = pq.ParquetFile(os.path.join(self.dir, "part-00000.parquet")).schema_arrow.names
        self.assertEqual(sorted(schema), ["image_rgb", "label_a"])

    def test_rgb_tensor_invariant_to_label_metadata(self):
        from src.rgb.dataset import RGBDataset
        ds = RGBDataset(mode="A", processed_train_dir=self.dir)
        t0, y0, meta0 = ds[0]
        t1, y1, meta1 = ds[1]
        self.assertEqual(tuple(t0.shape), (3, 256, 256))
        np.testing.assert_allclose(t0.numpy(), (self.img.astype(np.float32) / 255.0).transpose(2, 0, 1),
                                   atol=1e-6)
        self.assertTrue(torch_equal(t0, t1))  # identical pixels -> identical input
        self.assertNotEqual(y0, y1)           # only the label differs
        # bookkeeping metadata exists but is not part of the tensor
        self.assertIn("image_id", meta0)
        self.assertEqual(t0.numel(), 3 * 256 * 256)


def torch_equal(a, b):
    import torch
    return bool(torch.equal(a, b))


class TestAEPixelOnly(unittest.TestCase):
    """Area 5 (AE + MobileNetV3 hybrid): pixels only."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        self.img = img
        _make_block1_parquet(os.path.join(self.dir, "part-00000.parquet"),
                             [img, img.copy()], [0, 1])

    def tearDown(self):
        self._tmp.cleanup()

    def test_ae_tensor_invariant_to_metadata(self):
        from src.ae.dataset import AEDataset
        ds = AEDataset(split="train", data_dir=self.dir, return_metadata=True)
        t0, y0, meta0 = ds[0]
        t1, y1, meta1 = ds[1]
        self.assertEqual(tuple(t0.shape), tuple(t1.shape))
        self.assertTrue(bool((t0 == t1).all()))  # identical pixels -> identical input

    @unittest.skipUnless(
        os.path.exists(os.path.expanduser("~/.cache/torch/hub/checkpoints/mobilenet_v3_large-5c1a4163.pth")),
        "MobileNetV3 weights not cached",
    )
    def test_mobilenet_features_depend_only_on_pixels(self):
        import torch
        from src.ae.feature_extractor import MobileNetV3FeatureExtractor
        fe = MobileNetV3FeatureExtractor(device="cpu", use_amp=False)
        x = torch.from_numpy(self.img.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        with torch.no_grad():
            f1 = fe.extract(x)
            f2 = fe.extract(x.clone())  # identical pixels, separate tensor
        self.assertTrue(bool(torch.allclose(f1, f2)))
        with self.assertRaises(ValueError):
            fe.preprocess(torch.zeros(4, 10))  # non-image input rejected

    def test_fusion_matrix_contains_only_model_derived_scores(self):
        from src.ae.fusion import transform_fusion_features, FUSION_FEATURE_COLUMNS
        df = pd.DataFrame({c: [1.0, 2.0] for c in FUSION_FEATURE_COLUMNS})
        df["generator_name"] = ["SDXL", "Real"]  # metadata present in df...
        X = transform_fusion_features(df)        # ...but never enters X
        self.assertEqual(X.shape, (2, len(FUSION_FEATURE_COLUMNS)))


class TestBranchE(unittest.TestCase):
    """Area 6: Branch E uses decoded pixels only — no encoded-file metadata."""

    BRANCH_E_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src", "forensics", "branch_e")
    FORBIDDEN_CALLS = {"getexif", "_getexif", "getsize", "stat", "imread"}
    FORBIDDEN_ATTRS = {"quantization", "getexif", "_getexif"}

    def _iter_modules(self):
        for fn in sorted(os.listdir(self.BRANCH_E_DIR)):
            if fn.endswith(".py"):
                with open(os.path.join(self.BRANCH_E_DIR, fn), encoding="utf-8") as f:
                    yield fn, f.read()

    def test_no_encoded_file_metadata_access(self):
        for fn, src in self._iter_modules():
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    f = node.func
                    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                    self.assertNotIn(name, self.FORBIDDEN_CALLS,
                                     f"{fn}: forbidden call {name}()")
                    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                        self.assertFalse(f.value.id == "Image" and f.attr == "open",
                                         f"{fn}: PIL Image.open would read file containers")

    def test_extractors_take_only_the_image_tensor(self):
        from src.forensics.branch_e import (extract_branch_e_dct_features,
                                            extract_branch_e_recompression_features,
                                            extract_branch_e_phase_features,
                                            extract_branch_e_grid_features)
        for fn in [extract_branch_e_dct_features, extract_branch_e_recompression_features,
                   extract_branch_e_phase_features, extract_branch_e_grid_features]:
            params = list(inspect.signature(fn).parameters)
            self.assertEqual(params, ["image"], f"{fn.__name__} must take only the image")

    def test_branch_e_recompression_uses_inmemory_codec(self):
        src = dict(self._iter_modules())["recompression.py"]
        self.assertIn("imencode", src)
        self.assertIn("imdecode", src)

    def test_branch_e_features_pixel_deterministic(self):
        import torch
        from src.forensics.branch_e import extract_branch_e_features
        torch.manual_seed(0)
        img = torch.rand(3, 256, 256)
        f1 = extract_branch_e_features(img)
        f2 = extract_branch_e_features(img.clone())
        self.assertEqual(f1, f2)
        f3 = extract_branch_e_features(torch.rand(3, 256, 256))
        self.assertNotEqual(f1, f3)  # features actually depend on pixel content


class TestSampleAlignment(unittest.TestCase):
    """Area 7: sample IDs, labels and split alignment survive caching."""

    def test_shared_cache_roundtrip_alignment(self):
        from src.training.forensic_features import _write_shared_all111, _try_load_shared_all111
        names = ["fft_low_freq_ratio", "mfr_std"]
        X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float32)
        y = np.array([0, 1, 1], dtype=np.int64)
        meta = pd.DataFrame({
            "sample_idx": np.array([7, 8, 9], dtype=np.int64),
            "image_id": ["validation_000007", "validation_000008", "validation_000009"],
            "label_a": y, "label_b": np.array([0, 2, 5], dtype=np.int64),
            "generator_name": ["Real", "SDXL", "Midjourney"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            _write_shared_all111("validation", tmp, 256, names, X, y, meta)
            Xs, ys, ms = _try_load_shared_all111("validation", tmp, 256, ["mfr_std"])
            np.testing.assert_array_equal(Xs, X[:, [1]])
            np.testing.assert_array_equal(ys, y)
            self.assertEqual(list(ms["sample_idx"]), [7, 8, 9])
            self.assertEqual(list(ms["generator_name"]), ["Real", "SDXL", "Midjourney"])
            self.assertEqual(list(ms["image_id"]), list(meta["image_id"]))
            self.assertTrue((ms["label_a"].to_numpy() == y).all())


class TestCacheInvalidation(unittest.TestCase):
    """Area 8: stale/incompatible caches are detected."""

    def test_fingerprint_mismatch_detected(self):
        names = ["fft_low_freq_ratio", "mfr_std"]
        fp = feature_schema_fingerprint(names)
        verify_cache_schema(fp, names)  # matching passes
        verify_cache_schema(None, names)  # legacy (unstamped) passes name check
        with self.assertRaises(PixelOnlyContractError):
            verify_cache_schema("deadbeefdeadbeef", names)
        with self.assertRaises(PixelOnlyContractError):
            verify_cache_schema(feature_schema_fingerprint(names[::-1]), names)

    def test_metadata_in_cache_is_rejected_as_features(self):
        with self.assertRaises(PixelOnlyContractError):
            verify_cache_schema(None, ["fft_low_freq_ratio", "generator_name"])

    def test_tampered_shared_cache_fingerprint_raises(self):
        from src.training.forensic_features import _write_shared_all111, _try_load_shared_all111
        names = ["fft_low_freq_ratio", "mfr_std"]
        X = np.zeros((2, 2), dtype=np.float32)
        y = np.zeros(2, dtype=np.int64)
        meta = pd.DataFrame({
            "sample_idx": np.array([0, 1], dtype=np.int64),
            "image_id": ["validation_000000", "validation_000001"],
            "label_a": y, "label_b": np.array([0, 1], dtype=np.int64),
            "generator_name": ["Real", "SD2.1"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            _write_shared_all111("validation", tmp, 256, names, X, y, meta)
            json_path = os.path.join(tmp, "forensic_validation_r256_all111.json")
            with open(json_path, encoding="utf-8") as f:
                cmeta = json.load(f)
            self.assertIn("schema_fingerprint", cmeta)  # new caches are stamped
            cmeta["schema_fingerprint"] = "0000000000000000"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(cmeta, f)
            with self.assertRaises(PixelOnlyContractError):
                _try_load_shared_all111("validation", tmp, 256, names)


class TestSharedPreprocessing(unittest.TestCase):
    """Area 5 support: all pipelines share the one canonical preprocessing."""

    def test_canonical_preprocessing_contract_holds(self):
        verify_canonical_preprocessing()

    def test_all_pipelines_consume_block1_pixels(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in ["src/forensics/dataset_materializer.py", "src/rgb/dataset.py",
                    "src/ae/dataset.py"]:
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                src = f.read()
            self.assertIn("image_rgb", src, f"{rel} must read Block 1 pixel bytes")


if __name__ == "__main__":
    unittest.main()
