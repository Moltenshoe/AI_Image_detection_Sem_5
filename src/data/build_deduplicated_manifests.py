"""Build a global, ID-preserving deduplicated split manifest from raw Defactify Parquet.

This utility never edits source data. Duplicate equivalence is the transitive closure
of exact raw-byte, decoded-RGB-pixel, and canonical 256x256 RGB-input SHA-256 matches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
import io

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.materializer import PREPROCESSING_VERSION
from src.data.preprocessing import preprocess

SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}
GENERATOR_NAMES = {0: "Real", 1: "SD2.1", 2: "SDXL", 3: "SD3", 4: "DALL-E3", 5: "Midjourney"}
SPLIT_FILES = {"train": "train-*.parquet", "validation": "validation-*.parquet", "test": "test-*.parquet"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_sample_idx(source_files: Sequence[Path], file_path: Path, source_row: int) -> int:
    return sum(pq.ParquetFile(p).metadata.num_rows for p in source_files[:source_files.index(file_path)]) + int(source_row)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _hash_stream_columns(raw_dir: Path) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        paths = sorted(raw_dir.glob(SPLIT_FILES[split]))
        if not paths:
            raise FileNotFoundError(f"No raw Parquet files for split={split} in {raw_dir}")
        split_idx = 0
        for path in paths:
            pf = pq.ParquetFile(path)
            for rg_idx in range(pf.metadata.num_row_groups):
                # Keep memory bounded by processing one row group at a time.
                batch = pf.read_row_group(rg_idx, columns=["Image", "Label_A", "Label_B"])
                images = batch.column("Image").to_pylist()
                labels_a = batch.column("Label_A").to_pylist()
                labels_b = batch.column("Label_B").to_pylist()
                for row_in_rg, (image, label_a, label_b) in enumerate(zip(images, labels_a, labels_b)):
                    source_row = int(sum(pf.metadata.row_group(i).num_rows for i in range(rg_idx)) + row_in_rg)
                    raw_bytes = image["bytes"]
                    try:
                        with Image.open(io.BytesIO(raw_bytes)) as opened:
                            decoded = opened.convert("RGB")
                            width, height = decoded.size
                            pixel_bytes = decoded.tobytes()
                        canonical = preprocess(raw_bytes)
                        canonical_bytes = canonical.tobytes()
                    except Exception as exc:
                        raise ValueError(f"Image decode/preprocess failed at {path.name}:{source_row}: {exc}") from exc
                    la, lb = int(label_a), int(label_b)
                    if la not in (0, 1) or lb not in GENERATOR_NAMES or (la == 0) != (lb == 0):
                        raise ValueError(f"Invalid label mapping at {path.name}:{source_row}: Label_A={la}, Label_B={lb}")
                    records.append({
                        "split": split,
                        "sample_idx": split_idx,
                        "image_id": f"{split}_{split_idx:06d}",
                        "source_file": path.name,
                        "source_row": source_row,
                        "label_a": la,
                        "label_b": lb,
                        "generator_name": GENERATOR_NAMES[lb],
                        "original_bytes_sha256": sha256(raw_bytes),
                        "decoded_rgb_sha256": sha256(int(width).to_bytes(8,"big") + int(height).to_bytes(8,"big") + pixel_bytes),
                        "canonical_rgb256_sha256": sha256(canonical_bytes),
                        "original_width": width,
                        "original_height": height,
                    })
                    split_idx += 1
        expected_idx = split_idx
        print(f"hashed {split}: {expected_idx} images", flush=True)
    return pd.DataFrame.from_records(records)


def _deduplicate(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    uf = UnionFind(len(df))
    seen: Dict[Tuple[str, str], int] = {}
    hash_cols = ("original_bytes_sha256", "decoded_rgb_sha256", "canonical_rgb256_sha256")
    for i, row in enumerate(df.itertuples(index=False)):
        for col in hash_cols:
            key = (col, getattr(row, col))
            prev = seen.get(key)
            if prev is None:
                seen[key] = i
            else:
                uf.union(i, prev)
    grouped: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(df)):
        grouped[uf.find(i)].append(i)

    retained_mask = np.ones(len(df), dtype=bool)
    exclusion_reasons: List[Optional[str]] = [None] * len(df)
    duplicate_group_ids: List[Optional[str]] = [None] * len(df)
    group_rows: List[Dict[str, Any]] = []
    for members in grouped.values():
        if len(members) < 2:
            continue
        g = df.iloc[members]
        for field in ("label_a", "label_b", "generator_name"):
            vals = g[field].astype(str).unique().tolist()
            if len(vals) != 1:
                identities = g[["split", "sample_idx", "image_id", "label_a", "label_b", "generator_name"]].to_dict("records")
                raise ValueError(f"Conflicting {field} values in duplicate group: {identities}")
        ordered = sorted(members, key=lambda i: (SPLIT_ORDER[df.iloc[i]["split"]], int(df.iloc[i]["sample_idx"])))
        winner = ordered[0]
        winner_row = df.iloc[winner]
        group_id = f"dup_{len(group_rows):05d}"
        entries = []
        for idx in members:
            duplicate_group_ids[idx] = group_id
            row = df.iloc[idx]
            keep = idx == winner
            if not keep:
                retained_mask[idx] = False
            if row["split"] == winner_row["split"]:
                reason = "duplicate_within_split_lower_sample_idx"
            else:
                reason = f"lower_priority_split_than_{winner_row['split']}"
            exclusion_reasons[idx] = None if keep else reason
            entries.append({
                "split": str(row["split"]), "sample_idx": int(row["sample_idx"]),
                "image_id": str(row["image_id"]), "source_file": str(row["source_file"]),
                "source_row": int(row["source_row"]), "label_a": int(row["label_a"]),
                "label_b": int(row["label_b"]), "generator_name": str(row["generator_name"]),
                "retained": bool(keep), "exclusion_reason": None if keep else reason,
            })
        group_rows.append({
            "duplicate_group_id": group_id,
            "retained_sample": {"split": str(winner_row["split"]), "sample_idx": int(winner_row["sample_idx"]), "image_id": str(winner_row["image_id"])},
            "hashes": {c: str(winner_row[c]) for c in hash_cols},
            "members": sorted(entries, key=lambda e:(SPLIT_ORDER[e["split"]],e["sample_idx"])),
        })
    out = df.copy()
    out["retained"] = retained_mask
    out["exclusion_reason"] = exclusion_reasons
    out["duplicate_group_id"] = duplicate_group_ids
    excluded = out.loc[~retained_mask].copy()
    retained = out.loc[retained_mask].copy()

    # Verify exact uniqueness independently for each hash family after applying union exclusions.
    for col in hash_cols:
        if retained[col].duplicated().any():
            raise RuntimeError(f"Deduplicated retained set still contains repeated {col} values")
    return retained, excluded, group_rows


def build(raw_dir: Path, output_dir: Path) -> Dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {output_dir}")
    start = time.time()
    output_dir.mkdir(parents=True)
    samples = _hash_stream_columns(raw_dir)
    if samples["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs while constructing source manifests")
    retained, excluded, groups = _deduplicate(samples)
    expected_counts = {"train":42000,"validation":9000,"test":45000}
    source_counts = samples.groupby("split").size().to_dict()
    if source_counts != expected_counts:
        raise ValueError(f"Source split count mismatch: {source_counts}")
    retained_counts = retained.groupby(["split","label_a"]).size().to_dict()
    excluded_counts = excluded.groupby(["split","label_a"]).size().to_dict()

    # Save full and per-split ID-preserving manifests (no image bytes copied).
    samples.to_parquet(output_dir / "all_samples.parquet", index=False)
    retained.to_parquet(output_dir / "retained_samples.parquet", index=False)
    excluded.to_parquet(output_dir / "excluded_samples.parquet", index=False)
    split_counts: Dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        r = retained[retained.split == split].sort_values("sample_idx")
        e = excluded[excluded.split == split].sort_values("sample_idx")
        r.to_parquet(output_dir / f"{split}_retained.parquet", index=False)
        e.to_parquet(output_dir / f"{split}_excluded.parquet", index=False)
        split_counts[split] = {
            "source": int((samples.split == split).sum()),
            "retained": len(r), "excluded": len(e),
            "retained_label_a": {str(k): int(v) for k,v in r.label_a.value_counts().sort_index().items()},
            "excluded_label_a": {str(k): int(v) for k,v in e.label_a.value_counts().sort_index().items()},
        }
    (output_dir / "duplicate_groups.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    manifest_checksums = {}
    for name in (
        "all_samples.parquet", "retained_samples.parquet", "excluded_samples.parquet",
        "train_retained.parquet", "train_excluded.parquet",
        "validation_retained.parquet", "validation_excluded.parquet",
        "test_retained.parquet", "test_excluded.parquet", "duplicate_groups.json",
    ):
        manifest_checksums[name] = sha256((output_dir / name).read_bytes())
    report = {
        "manifest_version": "deduplicated_split_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_dir": str(raw_dir.resolve()), "source_files_preserved": True,
        "official_split_definitions_modified": False,
        "preprocessing_version": PREPROCESSING_VERSION,
        "hash_families": ["original_bytes_sha256", "decoded_rgb_sha256", "canonical_rgb256_sha256"],
        "duplicate_equivalence": "transitive closure of exact equality under any hash family",
        "canonical_priority": ["train", "validation", "test", "lowest sample_idx within chosen split"],
        "source_counts": {s:int(n) for s,n in samples.split.value_counts().items()},
        "split_counts": split_counts,
        "duplicate_group_count": len(groups), "excluded_row_count": len(excluded),
        "conflict_check": "passed: every duplicate group has one label_a, label_b, and generator_name",
        "integrity": {
            "source_ids_unique": True,
            "retained_ids_unique_within_split": True,
            "retained_hashes_unique_all_families": True,
            "all_labels_valid": True,
            "samples_with_decode_or_preprocess_error": 0,
        },
        "manifest_checksums_sha256": manifest_checksums,
        "elapsed_seconds": round(time.time()-start, 3),
        "software": {"python":platform.python_version(), "pandas":pd.__version__},
    }
    (output_dir / "integrity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Deduplicated Split Integrity Report — v1", "",
        f"Created: {report['created_at']}",
        "", "## Method", "",
        "All source images were hashed using original file bytes, decoded RGB pixels (including dimensions), and canonical 256×256 RGB bytes from the project's unchanged preprocessing pipeline. Duplicate groups are the transitive closure of exact matches in any hash family. Selection priority is train, then validation, then test; ties retain the lowest stable split-local sample_idx. IDs are not renumbered.",
        "", "No raw Parquet, processed source, official split definition, or historical experiment artifact was modified.",
        "", "## Counts", "", "| Split | Source | Retained | Excluded | Retained real | Retained AI |", "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train","validation","test"):
        c=split_counts[split]
        lines.append(f"| {split} | {c['source']} | {c['retained']} | {c['excluded']} | {c['retained_label_a'].get('0',0)} | {c['retained_label_a'].get('1',0)} |")
    lines += ["", f"Duplicate groups: {len(groups)}. Excluded rows: {len(excluded)}.", "", "## Outputs", "",
      "- `all_samples.parquet`: source rows with stable IDs and all fingerprints.",
      "- `retained_samples.parquet`, `excluded_samples.parquet`.",
      "- `<split>_retained.parquet` and `<split>_excluded.parquet` for each official split.",
      "- `duplicate_groups.json`: canonical sample and group membership/exclusion reasons.",
      "- `integrity_report.json`: machine-readable summary.", ""]
    (output_dir / "INTEGRITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    report["manifest_checksums_sha256"]["INTEGRITY_REPORT.md"] = sha256((output_dir / "INTEGRITY_REPORT.md").read_bytes())
    (output_dir / "integrity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT/"data/defactify/data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT/"outputs/data_integrity/deduplicated_split_v1")
    args=parser.parse_args()
    result=build(args.raw_dir,args.output_dir)
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
