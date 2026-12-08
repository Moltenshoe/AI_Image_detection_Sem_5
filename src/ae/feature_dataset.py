"""Block 2 — Feature-Space Dataset & Resumable Persistent Feature Cache (Branch B2).

Consumes Block 1 canonical images via AEDictAdapter without duplicating RGB
images or caching intermediate activation maps. Stores only compact pooled
[N, D] feature vectors and full identity/version metadata.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.materializer import PREPROCESSING_VERSION
from src.data.deduplicated_manifest import retained_sample_idxs, validate_identity_records

from .dataset import AEDictAdapter
from .feature_extractor import FeatureExtractorConfig, MobileNetV3FeatureExtractor


class InMemoryFeatureDataset(Dataset):
    """Dataset holding compact [N, D] feature vectors and sample identity metadata."""

    def __init__(
        self,
        features: torch.Tensor,
        labels: List[int],
        sample_idxs: List[int],
        image_ids: List[str],
        split: str,
        preprocessing_version: str,
        backbone_name: str,
        weights_id: str,
        feature_dim: int,
        preprocessing_config: Dict[str, Any],
        extractor_version: str,
        l2_normalize: bool = False,
        class_filter: Optional[Union[str, int]] = None,
        allowed_sample_idxs: Optional[Sequence[int]] = None,
    ) -> None:
        if features.ndim != 2 or features.size(1) != feature_dim:
            raise ValueError(
                f"Expected features shape [N, {feature_dim}], got {tuple(features.shape)}"
            )
        n = features.size(0)
        if not (len(labels) == len(sample_idxs) == len(image_ids) == n):
            raise ValueError("Feature tensor and metadata lists must have equal length.")

        self.features = features.float()
        self.labels = [int(v) for v in labels]
        self.sample_idxs = [int(v) for v in sample_idxs]
        self.image_ids = [str(v) for v in image_ids]
        self.split = split
        self.preprocessing_version = preprocessing_version
        self.backbone_name = backbone_name
        self.weights_id = weights_id
        self.feature_dim = int(feature_dim)
        self.preprocessing_config = dict(preprocessing_config)
        self.extractor_version = extractor_version
        self.l2_normalize = bool(l2_normalize)

        norm_filter: Optional[int] = None
        if class_filter in ("real", 0):
            norm_filter = 0
        elif class_filter in ("ai", 1):
            norm_filter = 1
        elif class_filter not in (None, "all"):
            raise ValueError(f"Invalid class_filter: {class_filter!r}")

        allowed_set = set(int(i) for i in allowed_sample_idxs) if allowed_sample_idxs is not None else None

        self._indices: List[int] = []
        for i, (lbl, s_idx) in enumerate(zip(self.labels, self.sample_idxs)):
            if norm_filter is not None and lbl != norm_filter:
                continue
            if allowed_set is not None and s_idx not in allowed_set:
                continue
            self._indices.append(i)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        orig_pos = self._indices[idx]
        return {
            "feature": self.features[orig_pos],
            "label_a": self.labels[orig_pos],
            "sample_idx": self.sample_idxs[orig_pos],
            "image_id": self.image_ids[orig_pos],
            "split": self.split,
        }


def save_feature_cache(
    dataset: InMemoryFeatureDataset,
    cache_path: str,
) -> str:
    """Persist compact [N, D] feature cache (never RGB images) with full version metadata."""
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    payload = {
        "features": dataset.features.cpu(),
        "labels": dataset.labels,
        "sample_idxs": dataset.sample_idxs,
        "image_ids": dataset.image_ids,
        "split": dataset.split,
        "preprocessing_version": dataset.preprocessing_version,
        "backbone_name": dataset.backbone_name,
        "weights_id": dataset.weights_id,
        "feature_dim": dataset.feature_dim,
        "preprocessing_config": dataset.preprocessing_config,
        "extractor_version": dataset.extractor_version,
        "l2_normalize": dataset.l2_normalize,
    }
    tmp_path = f"{cache_path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, cache_path)
    return cache_path


def load_feature_cache(
    cache_path: str,
    expected_split: str,
    extractor_config: FeatureExtractorConfig,
    class_filter: Optional[Union[str, int]] = None,
    allowed_sample_idxs: Optional[Sequence[int]] = None,
    expected_num_samples: Optional[int] = None,
) -> InMemoryFeatureDataset:
    """Load versioned feature cache and reject if split, backbone, or preprocessing differs."""
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)

    checks = [
        ("split", expected_split),
        ("preprocessing_version", PREPROCESSING_VERSION),
        ("backbone_name", extractor_config.backbone_name),
        ("weights_id", extractor_config.weights_id),
        ("feature_dim", extractor_config.feature_dim),
        ("preprocessing_config", extractor_config.preprocessing_config),
        ("extractor_version", extractor_config.extractor_version),
        ("l2_normalize", extractor_config.l2_normalize),
    ]
    for key, expected in checks:
        actual = payload.get(key)
        if actual != expected:
            raise ValueError(
                f"Feature cache invalidated ({cache_path}): "
                f"expected {key}={expected!r}, found {actual!r}."
            )

    features = payload["features"]
    labels = payload["labels"]
    sample_idxs = payload["sample_idxs"]
    image_ids = payload["image_ids"]

    if features.ndim != 2 or features.size(1) != extractor_config.feature_dim:
        raise ValueError(
            f"Feature cache dimension mismatch in {cache_path}: "
            f"expected [N, {extractor_config.feature_dim}], got {tuple(features.shape)}."
        )
    if not (len(labels) == len(sample_idxs) == len(image_ids) == features.size(0)):
        raise ValueError(f"Corrupt feature cache metadata lengths in {cache_path}.")
    if expected_num_samples is not None and features.size(0) != expected_num_samples:
        raise ValueError(
            f"Feature cache sample count mismatch in {cache_path}: "
            f"expected {expected_num_samples}, got {features.size(0)}."
        )

    validate_identity_records(expected_split, sample_idxs, image_ids, labels)

    return InMemoryFeatureDataset(
        features=features,
        labels=labels,
        sample_idxs=sample_idxs,
        image_ids=image_ids,
        split=payload["split"],
        preprocessing_version=payload["preprocessing_version"],
        backbone_name=payload["backbone_name"],
        weights_id=payload["weights_id"],
        feature_dim=payload["feature_dim"],
        preprocessing_config=payload["preprocessing_config"],
        extractor_version=payload["extractor_version"],
        l2_normalize=payload["l2_normalize"],
        class_filter=class_filter,
        allowed_sample_idxs=allowed_sample_idxs,
    )


@torch.no_grad()
def extract_features_from_dataset(
    image_dataset: Union[AEDictAdapter, Dataset],
    extractor: MobileNetV3FeatureExtractor,
    batch_size: int = 32,
    num_workers: int = 2,
    cache_path: Optional[str] = None,
    checkpoint_every_batches: int = 50,
    overwrite: bool = False,
) -> InMemoryFeatureDataset:
    """Extract compact feature vectors with optional resumable persistent caching."""
    split_name = getattr(image_dataset, "split", "unknown")

    if cache_path is not None and os.path.isfile(cache_path) and not overwrite:
        return load_feature_cache(
            cache_path=cache_path,
            expected_split=split_name,
            extractor_config=extractor.config,
            expected_num_samples=len(image_dataset),
        )

    partial_path = f"{cache_path}.partial.pt" if cache_path is not None else None
    feats_list: List[torch.Tensor] = []
    labels: List[int] = []
    sample_idxs: List[int] = []
    image_ids: List[str] = []
    start_idx = 0

    if partial_path is not None and os.path.isfile(partial_path) and not overwrite:
        partial = torch.load(partial_path, map_location="cpu", weights_only=False)
        expected_ids = retained_sample_idxs(split_name)
        if expected_ids is not None:
            expected_order = sorted(expected_ids)
            partial_ids = [int(x) for x in partial.get("sample_idxs", [])]
            if partial_ids != expected_order[:len(partial_ids)]:
                raise ValueError(f"Partial feature cache IDs do not match active deduplicated {split_name} manifest: {partial_path}")
        if (
            partial.get("split") == split_name
            and partial.get("backbone_name") == extractor.config.backbone_name
            and partial.get("weights_id") == extractor.config.weights_id
            and partial.get("preprocessing_version") == PREPROCESSING_VERSION
        ):
            prev_feats = partial["features"]
            start_idx = prev_feats.size(0)
            if start_idx > 0:
                feats_list.append(prev_feats)
                labels = list(partial["labels"])
                sample_idxs = list(partial["sample_idxs"])
                image_ids = list(partial["image_ids"])

    remaining_ds = (
        Subset(image_dataset, list(range(start_idx, len(image_dataset))))
        if start_idx > 0
        else image_dataset
    )
    loader = DataLoader(
        remaining_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=extractor.device.type == "cuda",
    )

    for b_idx, batch in enumerate(loader, start=1):
        feats = extractor.extract(batch["image"]).cpu()
        feats_list.append(feats)
        labels.extend(int(v) for v in torch.as_tensor(batch["label_a"]).tolist())
        sample_idxs.extend(int(v) for v in torch.as_tensor(batch["sample_idx"]).tolist())
        image_ids.extend(str(v) for v in batch["image_id"])

        if (
            partial_path is not None
            and checkpoint_every_batches > 0
            and b_idx % checkpoint_every_batches == 0
        ):
            os.makedirs(os.path.dirname(os.path.abspath(partial_path)), exist_ok=True)
            torch.save(
                {
                    "features": torch.cat(feats_list, dim=0),
                    "labels": labels,
                    "sample_idxs": sample_idxs,
                    "image_ids": image_ids,
                    "split": split_name,
                    "backbone_name": extractor.config.backbone_name,
                    "weights_id": extractor.config.weights_id,
                    "preprocessing_version": PREPROCESSING_VERSION,
                },
                partial_path,
            )

    all_feats = (
        torch.cat(feats_list, dim=0)
        if feats_list
        else torch.empty((0, extractor.feature_dim), dtype=torch.float32)
    )
    ds = InMemoryFeatureDataset(
        features=all_feats,
        labels=labels,
        sample_idxs=sample_idxs,
        image_ids=image_ids,
        split=split_name,
        preprocessing_version=PREPROCESSING_VERSION,
        backbone_name=extractor.config.backbone_name,
        weights_id=extractor.config.weights_id,
        feature_dim=extractor.feature_dim,
        preprocessing_config=extractor.config.preprocessing_config,
        extractor_version=extractor.config.extractor_version,
        l2_normalize=extractor.config.l2_normalize,
        class_filter=None,
    )
    validate_identity_records(split_name, ds.sample_idxs, ds.image_ids, ds.labels)
    if cache_path is not None:
        save_feature_cache(ds, cache_path)
        if partial_path is not None and os.path.isfile(partial_path):
            os.remove(partial_path)
    return ds
