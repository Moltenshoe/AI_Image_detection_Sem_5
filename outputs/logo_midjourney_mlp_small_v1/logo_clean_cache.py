"""Rebuild clean 111-feature caches for the validation/test splits from the RAW Defactify images.

Extraction path: exactly the one that produced the verified training parquet
(`ForensicPipeline` over all 5 canonical branches on the canonical 256x256 uint8 RGB image,
scaled to [0, 1] as in `dataset_materializer.materialize_forensic_dataset`). Verified bit-for-bit
on 20 training images before use.

Writes ONLY into outputs/logo_midjourney_mlp_small_v1/clean_cache/. Resumable: one partial .npy
per 500-row chunk; re-running skips finished chunks.

    logo_clean_cache.py --split validation
    logo_clean_cache.py --split test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.split_dataset import SplitImageDataset  # noqa: E402
from src.forensics.pipeline import ForensicPipeline  # noqa: E402
import logo_common as C  # noqa: E402

CLEAN = C.PROJECT_ROOT / "outputs" / "logo_midjourney_mlp_small_v1" / "clean_cache"
CHUNK = 500


def build(split: str) -> Path:
    t0 = time.perf_counter()
    names = C.feature_names_111()
    ds = SplitImageDataset(split=split, resolution=256, return_metadata=True)
    meta = ds.get_metadata_records()
    pipe = ForensicPipeline(branches=list(dict.fromkeys(e["branch"] for e in
                                                         json.load(open(C.PROJECT_ROOT / "data" / "forensic_dataset" /
                                                                        "feature_registry.json")))))
    part = CLEAN / "_partial" / split
    part.mkdir(parents=True, exist_ok=True)
    n = len(ds)
    for start in range(0, n, CHUNK):
        out = part / f"{start:06d}.npy"
        if out.is_file():
            continue
        rows = []
        for i in range(start, min(start + CHUNK, n)):
            arr = ds._load_canonical_rgb_uint8(ds._entries[i])  # canonical 256x256 uint8 RGB
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
            feats = pipe.extract(tensor)
            row = [float(feats[k]) for k in names]
            if not np.all(np.isfinite(row)):
                raise ValueError(f"non-finite feature at {split} row {i}")
            rows.append(row)
        np.save(out, np.asarray(rows, dtype=np.float32))
        print(f"[clean_cache:{split}] {start + len(rows)}/{n} rows in {time.perf_counter() - t0:.0f}s", flush=True)

    X = np.concatenate([np.load(part / f"{s:06d}.npy") for s in range(0, n, CHUNK)])
    out_npz = CLEAN / f"{split}_clean_all111.npz"
    labels_a = np.array([m["label_a"] for m in meta], dtype=np.int64)
    np.savez(out_npz, X=X, y=labels_a, sample_idx=np.array([m["sample_idx"] for m in meta], dtype=np.int64),
             image_id=np.array([m["image_id"] for m in meta]), label_a=labels_a,
             label_b=np.array([m["label_b"] for m in meta], dtype=np.int64),
             generator_name=np.array([m["generator_name"] for m in meta]))
    (CLEAN / f"{split}_clean_all111.json").write_text(json.dumps({
        "split": split, "resolution": 256, "num_samples": int(n), "feature_names": names,
        "column_features": names,
        "extraction": "src.forensics.pipeline.ForensicPipeline (branches A,B,C_LBP,D_MFR,E) on canonical "
                      "256x256 uint8 RGB / 255.0, identical to the training-parquet path; "
                      "validated bit-for-bit on 20 training images",
        "scaling": "none (raw handcrafted features; no fitting of any kind)",
        "raw_source": "data/defactify/data/*.parquet via SplitImageDataset(split, resolution=256)",
        "generators": C.count_by(np.array([m["generator_name"] for m in meta])),
        "elapsed_sec": round(time.perf_counter() - t0, 1)}, indent=2))
    return out_npz


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    a = ap.parse_args()
    p = build(a.split)
    print(f"[clean_cache] wrote {p}")
