"""Access the active ID-preserving duplicate-filtered dataset manifest.

Set ``MINOR_DEDUP_MANIFEST_DIR`` to the generated
``outputs/data_integrity/deduplicated_split_v1`` directory. With no environment
setting, normal project behavior remains unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Set

import pandas as pd

ENV_VAR = "MINOR_DEDUP_MANIFEST_DIR"
DATASET_VERSION = "defactify_v1_deduplicated_split_v1"


def manifest_dir() -> Optional[Path]:
    value = os.environ.get(ENV_VAR)
    return Path(value).expanduser().resolve() if value else None


@lru_cache(maxsize=3)
def _load_retained_frame(directory: str, split: str) -> pd.DataFrame:
    root = Path(directory)
    report_path = root / "integrity_report.json"
    manifest_path = root / f"{split}_retained.parquet"
    if not report_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Incomplete deduplicated manifest for split={split}: {root}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("manifest_version") != "deduplicated_split_v1":
        raise ValueError(f"Unsupported deduplicated manifest version in {report_path}")
    checksums = report.get("manifest_checksums_sha256")
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError(f"Manifest checksums missing from {report_path}")
    for name, expected in checksums.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Manifest artifact missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Manifest checksum mismatch for {path}")
    df = pd.read_parquet(
        manifest_path,
        columns=["split", "sample_idx", "image_id", "label_a", "label_b", "source_file", "source_row"],
    )
    if set(df["split"].astype(str)) != {split}:
        raise ValueError(f"Manifest split mismatch: expected {split}")
    if df["sample_idx"].duplicated().any() or df["image_id"].duplicated().any():
        raise ValueError(f"Duplicate IDs in retained manifest for {split}")
    if not df["sample_idx"].map(lambda x: int(x) >= 0).all():
        raise ValueError(f"Invalid sample_idx in retained manifest for {split}")
    if not df["label_b"].isin([0, 1, 2, 3, 4, 5]).all():
        raise ValueError(f"Invalid generator labels in retained manifest for {split}")
    if ((df["label_a"] == 0) != (df["label_b"] == 0)).any():
        raise ValueError(f"Inconsistent class/generator mapping in retained manifest for {split}")
    if not df["sample_idx"].map(lambda x: int(x) >= 0).all():
        raise ValueError(f"Invalid sample_idx in retained manifest for {split}")
    df = df.sort_values("sample_idx").reset_index(drop=True)
    if df["image_id"].astype(str).tolist() != [f"{split}_{int(i):06d}" for i in df["sample_idx"]]:
        raise ValueError(f"Non-canonical image IDs in retained manifest for {split}")
    return df


def _load_retained_ids(directory: str, split: str) -> frozenset[int]:
    return frozenset(int(x) for x in _load_retained_frame(directory, split)["sample_idx"].tolist())


def validate_dataset_entries(
    split: str,
    entries: Sequence[Any],
    *,
    class_filter: Optional[int] = None,
    allowed_sample_idxs: Optional[Iterable[int]] = None,
    parquet_paths: Optional[Sequence[str]] = None,
    materialized: bool = False,
) -> None:
    """Ensure a Parquet-backed dataset indexes exactly the active retained rows.

    For raw splits, also verify source-file/row mapping; for materialized train,
    verify stable IDs and labels because source paths intentionally differ.
    """
    root = manifest_dir()
    if root is None:
        return
    expected = _load_retained_frame(str(root), split)
    if allowed_sample_idxs is not None:
        allowed = {int(x) for x in allowed_sample_idxs}
        expected = expected[expected["sample_idx"].isin(allowed)]
    if class_filter is not None:
        expected = expected[expected["label_a"] == int(class_filter)]
    expected_by_id = {int(row.sample_idx): row for row in expected.itertuples(index=False)}
    actual_by_id = {int(entry.sample_idx): entry for entry in entries}
    if len(actual_by_id) != len(entries) or set(actual_by_id) != set(expected_by_id):
        raise ValueError(
            f"{split} dataset IDs differ from deduplicated manifest: "
            f"expected={len(expected_by_id)}, actual={len(actual_by_id)}"
        )

    file_offsets: Dict[int, list[int]] = {}
    parquet_metadata: Dict[int, Any] = {}
    for sample_idx, entry in actual_by_id.items():
        row = expected_by_id[sample_idx]
        if int(entry.label_a) != int(row.label_a):
            raise ValueError(f"{split} label mismatch for sample_idx={sample_idx}")
        if str(entry.image_id) != str(row.image_id):
            raise ValueError(f"{split} image_id mismatch for sample_idx={sample_idx}")
        if hasattr(entry, "label_b") and entry.label_b is not None:
            if int(entry.label_b) != int(row.label_b):
                raise ValueError(f"{split} generator-label mismatch for sample_idx={sample_idx}")
        if not materialized and parquet_paths is not None:
            file_idx, rg_idx, row_in_rg = int(entry.file_idx), int(entry.rg_idx), int(entry.row_in_rg)
            if file_idx not in file_offsets:
                import pyarrow.parquet as pq
                parquet_metadata[file_idx] = pq.ParquetFile(parquet_paths[file_idx]).metadata
                running = 0
                file_offsets[file_idx] = []
                for row_group_idx in range(parquet_metadata[file_idx].num_row_groups):
                    file_offsets[file_idx].append(running)
                    running += parquet_metadata[file_idx].row_group(row_group_idx).num_rows
            actual_source_row = file_offsets[file_idx][rg_idx] + row_in_rg
            if os.path.basename(parquet_paths[file_idx]) != str(row.source_file) or actual_source_row != int(row.source_row):
                raise ValueError(f"{split} source mapping mismatch for sample_idx={sample_idx}")


def validate_identity_records(
    split: str,
    sample_idxs: Sequence[int],
    image_ids: Sequence[str],
    labels: Sequence[int],
) -> None:
    """Check cached feature identities and labels against the active manifest."""
    root = manifest_dir()
    if root is None:
        return
    expected = _load_retained_frame(str(root), split).set_index("sample_idx")
    ids = [int(x) for x in sample_idxs]
    if len(ids) != len(set(ids)) or set(ids) != set(int(x) for x in expected.index):
        raise ValueError(f"{split} feature cache sample IDs differ from the active deduplicated manifest")
    if len(image_ids) != len(ids) or len(labels) != len(ids):
        raise ValueError(f"{split} feature cache identity arrays have inconsistent lengths")
    for sample_idx, image_id, label in zip(ids, image_ids, labels):
        row = expected.loc[sample_idx]
        if str(image_id) != str(row["image_id"]) or int(label) != int(row["label_a"]):
            raise ValueError(f"{split} feature cache identity/label mismatch for sample_idx={sample_idx}")


def retained_sample_idxs(split: str) -> Optional[Set[int]]:
    """Return retained original sample IDs, or None when no audit manifest is active."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unsupported split: {split}")
    root = manifest_dir()
    if root is None:
        return None
    return set(_load_retained_ids(str(root), split))


def expected_retained_count(split: str) -> Optional[int]:
    ids = retained_sample_idxs(split)
    return None if ids is None else len(ids)
