"""Focused synthetic tests for active RGB/PiD contracts and optional cache integrity."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.experiments.registry import build_default_registry
from src.rgb.input_contract import CHANNEL_ORDERS, INPUT_CHANNELS, resolve_input_kind, validate_rgb_tensor
from src.rgb.pid_cache import PiDCacheError, PiDZarrCache, build_pid_cache_from_dataset
from src.rgb.split_dataset import RGBSplitDataset
from src.training.models import MobileNetV3Classifier, ShuffleNetV2Classifier, _adapt_first_conv


class SyntheticSplit:
    split = "train"
    resolution = 128
    train_fraction = 1.0
    sample_idxs = [4, 9]
    image_ids = ["train_000004", "train_000009"]
    labels = [0, 1]

    def __len__(self):
        return 2

    def __getitem__(self, index):
        rgb = torch.full((3, self.resolution, self.resolution), 0.25 + index * 0.1)
        return rgb, self.labels[index], {
            "sample_idx": self.sample_idxs[index],
            "image_id": self.image_ids[index],
            "label_a": self.labels[index],
        }


class TestActiveRGBContract(unittest.TestCase):
    def test_inputs_are_rgb_or_rgb_pid_with_exact_order(self):
        self.assertEqual(INPUT_CHANNELS, {"rgb": 3, "rgb_pid": 6})
        self.assertEqual(CHANNEL_ORDERS["rgb_pid"], ("R", "G", "B", "PiD_R", "PiD_G", "PiD_B"))
        validate_rgb_tensor(torch.zeros(3, 8, 8), "rgb")
        validate_rgb_tensor(torch.zeros(6, 8, 8), "rgb_pid")
        with self.assertRaises(ValueError):
            validate_rgb_tensor(torch.zeros(9, 8, 8), "rgb_pid")
        with self.assertRaises(ValueError):
            resolve_input_kind({"input": "rgb_lab"})

    def test_registry_has_exact_active_matrix_and_unchanged_ae_family(self):
        registry = build_default_registry()
        rgb = registry.filter(pipeline="rgb")
        ae = [cfg for cfg in registry.filter() if cfg.pipeline in ("ae", "hybrid")]
        self.assertEqual(len(rgb), 11)
        self.assertEqual(len(ae), 5)
        self.assertTrue(all("lab" not in str(cfg.feature_representation).lower() for cfg in rgb))

    def test_resize_is_done_by_base_dataset_before_pid(self):
        resized = torch.full((3, 16, 16), 0.4)

        class Base:
            split = "train"
            resolution = 16
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            def __len__(self):
                return 1
            def __getitem__(self, index):
                return resized, 1, {"sample_idx": 1, "image_id": "train_000001", "label_a": 1}
            def get_metadata_records(self):
                return []

        pid = torch.ones(3, 16, 16)
        with patch("src.rgb.split_dataset.SplitImageDataset", Base), \
             patch("src.rgb.split_dataset.compute_pid_residual", return_value=pid) as compute:
            ds = RGBSplitDataset(split="train", resolution=16, input_kind="rgb_pid")
            image, _, _ = ds[0]
        passed = compute.call_args.args[0]
        self.assertEqual(tuple(passed.shape), (3, 16, 16))
        self.assertTrue(torch.equal(passed, resized))
        self.assertEqual(tuple(image.shape), (6, 16, 16))
        self.assertTrue(torch.equal(image[:3], resized))
        self.assertTrue(torch.equal(image[3:], pid))

    def test_expanded_backbone_stems_keep_rgb_and_zero_added_weights(self):
        torch.manual_seed(18)
        conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
        expanded = _adapt_first_conv(conv, 6)
        self.assertTrue(torch.equal(expanded.weight[:, :3], conv.weight))
        self.assertEqual(torch.count_nonzero(expanded.weight[:, 3:]).item(), 0)
        self.assertTrue(torch.equal(expanded.bias, conv.bias))

    def test_active_modules_do_not_import_lab(self):
        import importlib
        active_modules = (
            "src.rgb.input_contract", "src.rgb.split_dataset", "src.rgb.dataset",
            "src.rgb.pipeline", "src.rgb.materializer", "src.rgb.pid_cache",
            "src.rgb.train_run", "src.rgb.test_run", "src.training.models",
            "src.training.runner", "src.evaluation.evaluator", "src.experiments.registry",
        )
        for name in active_modules:
            module = importlib.import_module(name)
            sources = []
            file = getattr(module, "__file__", None)
            if file and file.endswith(".py"):
                with open(file, encoding="utf-8") as handle:
                    sources.append(handle.read())
            for source in sources:
                self.assertNotIn("branch_a_lab", source, msg=f"{name} references Lab")
                self.assertNotIn("extract_branch_a", source, msg=f"{name} references Lab extractor")

    def test_constructor_stems_zero_pi_d_channels(self):
        for model_cls, variant in (
            (MobileNetV3Classifier, "small"), (MobileNetV3Classifier, "large"),
            (ShuffleNetV2Classifier, "small"), (ShuffleNetV2Classifier, "large"),
        ):
            model = model_cls(in_channels=6, variant=variant, pretrained=False)
            stem = model.backbone.features[0][0] if model_cls is MobileNetV3Classifier else model.backbone.conv1[0]
            self.assertEqual(stem.weight.shape[1], 6)
            self.assertEqual(torch.count_nonzero(stem.weight[:, 3:]).item(), 0,
                             msg=f"PiD stem channels not zero for {model_cls.__name__}-{variant}")

    def test_backbone_output_parity_with_zero_pid_channels(self):
        cases = (
            (MobileNetV3Classifier, "small"),
            (MobileNetV3Classifier, "large"),
            (ShuffleNetV2Classifier, "small"),
            (ShuffleNetV2Classifier, "large"),
        )
        torch.manual_seed(7)
        for model_cls, variant in cases:
            rgb_model = model_cls(in_channels=3, variant=variant, pretrained=False).eval()
            six_model = model_cls(in_channels=6, variant=variant, pretrained=False).eval()
            state = rgb_model.state_dict()
            stem_key = next(key for key, value in six_model.state_dict().items()
                            if value.ndim == 4 and value.shape[1] == 6)
            expanded_weight = six_model.state_dict()[stem_key].clone()
            rgb_weight = state[stem_key]
            expanded_weight.zero_()
            expanded_weight[:, :3] = rgb_weight
            state[stem_key] = expanded_weight
            six_model.load_state_dict(state)
            x = torch.rand(1, 3, 64, 64)
            with torch.no_grad():
                rgb_logits = rgb_model(x)
                pid_logits = six_model(torch.cat((x, torch.zeros_like(x)), dim=1))
            self.assertTrue(torch.allclose(rgb_logits, pid_logits, atol=1e-6, rtol=1e-5),
                            msg=f"initial zero-PiD parity failed for {model_cls.__name__}-{variant}")


class TestSyntheticPiDCache(unittest.TestCase):
    def setUp(self):
        try:
            import zarr  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"zarr is unavailable: {exc}")

    def test_round_trip_identity_checksum_and_incomplete_rejection(self):
        expected_records = ("train", [4, 9], ["train_000004", "train_000009"], [0, 1])
        with tempfile.TemporaryDirectory(prefix="minor-pid-cache-test-") as temporary:
            path = Path(temporary) / "train.zarr"
            with patch("src.rgb.pid_cache.manifest_dir", return_value=Path(temporary)), \
                 patch("src.rgb.pid_cache.active_manifest_checksum", return_value="a" * 64), \
                 patch("src.rgb.pid_cache.validate_identity_records", side_effect=lambda *args: self.assertEqual(args, expected_records)):
                result = build_pid_cache_from_dataset(SyntheticSplit(), path)
                self.assertTrue(path.is_dir())
                self.assertEqual(result["sample_count"], 2)
                cache = PiDZarrCache(path, expected_split="train", expected_resolution=128,
                                     expected_manifest_checksum="a" * 64)
                item = cache.get(4, "train_000004", 0)
                self.assertEqual(tuple(item.shape), (3, 128, 128))
                self.assertTrue(torch.isfinite(item).all())
                rgb, _, _ = SyntheticSplit()[0]
                from src.rgb.branch_b_nqp.pid import compute_pid_residual
                self.assertTrue(torch.equal(item, compute_pid_residual(rgb, s=0.2, sample_id="train_000004")))
                with self.assertRaises(PiDCacheError):
                    cache.get(4, "train_000004", 1)
                import zarr
                incomplete = Path(temporary) / "incomplete.zarr"
                zarr.open_group(str(incomplete), mode="w").attrs.update({"status": "building"})
                with self.assertRaises(PiDCacheError):
                    PiDZarrCache(incomplete, expected_split="train", expected_resolution=128,
                                 expected_manifest_checksum="a" * 64)
                with self.assertRaises(PiDCacheError):
                    PiDZarrCache(path, expected_split="train", expected_resolution=128,
                                 expected_manifest_checksum="b" * 64)
                writable = zarr.open_group(str(path), mode="r+")
                corrupt = np.asarray(writable["pid"][0]).copy()
                corrupt[0, 0, 0] += 1.0
                writable["pid"][0] = corrupt
                reader = PiDZarrCache(path, expected_split="train", expected_resolution=128,
                                       expected_manifest_checksum="a" * 64)
                with self.assertRaises(PiDCacheError):
                    reader.get(4, "train_000004", 0)

    def test_test_split_build_is_rejected_before_reading(self):
        dataset = SyntheticSplit()
        dataset.split = "test"
        with tempfile.TemporaryDirectory(prefix="minor-pid-cache-test-") as temporary:
            with self.assertRaises(PiDCacheError):
                build_pid_cache_from_dataset(dataset, Path(temporary) / "test.zarr")


if __name__ == "__main__":
    unittest.main()
