"""Phase 2.2b — Family structure verification + content-level near-duplicate check.

1. Verifies every (caption, official_split) group is an exact whole multiple of the
   6-row source family {Real, SD2.1, SDXL, SD3, DALL-E3, Midjourney} -> source
   families never cross the official (and therefore project) splits.
2. For caption strings that span project splits (the previously reported "31 shared
   families"), decode only those rows and compare perceptual hashes cross-split to
   test whether same-caption images are actually related content (near-duplicates)
   or merely generic captions reused for different images.

Reads only; writes only under audit/phase2/.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
import io

PROJECT_ROOT = Path(__file__).resolve().parents[4]
MAN = PROJECT_ROOT / "outputs" / "data_integrity" / "deduplicated_split_v1"
RAW_DIR = PROJECT_ROOT / "data" / "defactify" / "data"
PHASE2 = PROJECT_ROOT / "outputs" / "rgb_v2_final_evaluation_v1" / "audit" / "phase2"


def dhash(img: Image.Image, size: int = 8) -> int:
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)

    # ---- 1. structural verification ----
    frames = []
    for p in sorted(glob.glob(str(RAW_DIR / "*.parquet"))):
        t = pd.read_parquet(p, columns=["Caption", "Label_A", "Label_B"])
        t["official_split"] = Path(p).name.split("-")[0]
        frames.append(t)
    raw = pd.concat(frames, ignore_index=True)

    g = raw.groupby(["Caption", "official_split"])["Label_B"]
    size_ok = (g.size() % 6 == 0)
    comp_ok = g.apply(lambda x: sorted(x.tolist()) == sorted([0, 1, 2, 3, 4, 5] * (len(x) // 6)))
    struct = {
        "groups_total": int(len(g.size())),
        "all_group_sizes_multiple_of_6": bool(size_ok.all()),
        "all_groups_whole_family_multiples": bool(comp_ok.all()),
        "nonconforming_groups": int((~comp_ok).sum()),
    }

    # project split <-> official split mapping
    man = pd.read_parquet(MAN / "all_samples.parquet",
                          columns=["split", "sample_idx", "source_file", "source_row",
                                   "label_a", "generator_name"])
    man["official_split"] = man["source_file"].str.split("-").str[0]
    mapping_1to1 = bool((man.groupby("official_split")["split"].nunique() == 1).all()
                        and (man.groupby("split")["official_split"].nunique() == 1).all())
    struct["project_split_equals_official_split"] = mapping_1to1

    # ---- 2. cross-split same-caption rows -> content near-dup check ----
    cap_map = {}
    for sf, grp in man.groupby("source_file"):
        pf = pq.ParquetFile(RAW_DIR / sf)
        caps = pf.read(columns=["Caption"]).column("Caption").to_pylist()
        for i, c in enumerate(caps):
            cap_map[(sf, i)] = c
    man["caption"] = [cap_map[(sf, int(r))] for sf, r in
                      zip(man["source_file"], man["source_row"])]

    cap_split = man.groupby("caption")["split"].agg(lambda x: sorted(set(x)))
    shared_caps = [c for c, s in cap_split.items() if len(s) > 1]

    # rows involved (retained manifests only)
    exc = pd.read_parquet(MAN / "excluded_samples.parquet", columns=["split", "sample_idx"])
    exc_set = set(zip(exc["split"].astype(str), exc["sample_idx"].astype(int)))
    man["retained"] = [(s, int(i)) not in exc_set for s, i in
                       zip(man["split"], man["sample_idx"])]
    rows_needed = man[man["retained"] & man["caption"].isin(shared_caps)].copy()

    # decode only the needed rows, grouped by shard row-group
    imgs: Dict[tuple, int] = {}
    for sf, grp in rows_needed.groupby("source_file"):
        pf = pq.ParquetFile(RAW_DIR / sf)
        offsets = np.cumsum([0] + [pf.metadata.row_group(i).num_rows
                                   for i in range(pf.metadata.num_row_groups)])
        rg_of = {r: int(np.searchsorted(offsets, r, side="right") - 1)
                 for r in grp["source_row"].astype(int)}
        by_rg: Dict[int, List[int]] = {}
        for r, rg in rg_of.items():
            by_rg.setdefault(rg, []).append(r)
        for rg, rowlist in by_rg.items():
            batch = pf.read_row_group(rg, columns=["Image"])
            col = batch.column("Image").to_pylist()
            base = int(offsets[rg])
            for r in rowlist:
                raw_bytes = col[r - base]["bytes"]
                img = Image.open(io.BytesIO(raw_bytes))
                imgs[(sf, r)] = dhash(img)

    rows_needed["dhash"] = [imgs.get((sf, int(r)), -1) for sf, r in
                            zip(rows_needed["source_file"], rows_needed["source_row"])]

    # cross-split same-caption pairwise Hamming distances
    pair_stats: List[Dict[str, Any]] = []
    for cap in shared_caps:
        sub = rows_needed[rows_needed["caption"] == cap]
        for s1, s2 in (("train", "test"), ("train", "validation"), ("validation", "test")):
            a = sub[sub["split"] == s1]["dhash"].tolist()
            b = sub[sub["split"] == s2]["dhash"].tolist()
            if not a or not b:
                continue
            dists = [hamming(x, y) for x in a for y in b if x >= 0 and y >= 0]
            if not dists:
                continue
            pair_stats.append({
                "caption": cap[:80], "split_pair": f"{s1}|{s2}",
                "n_pairs": len(dists),
                "min_hamming": int(min(dists)),
                "median_hamming": float(np.median(dists)),
                "frac_hamming_le_6": round(float(np.mean([d <= 6 for d in dists])), 4),
            })
    pd.DataFrame(pair_stats).to_csv(PHASE2 / "shared_caption_neardup_pairs.csv", index=False)

    all_min = [p["min_hamming"] for p in pair_stats]
    summary = {
        "structural_verification": struct,
        "shared_caption_strings_across_project_splits": len(shared_caps),
        "rows_involved": {
            "train": int((rows_needed["split"] == "train").sum()),
            "validation": int((rows_needed["split"] == "validation").sum()),
            "test": int((rows_needed["split"] == "test").sum())},
        "cross_split_same_caption_content_check": {
            "method": "64-bit dHash (8x8 gradient) Hamming distance, decoded originals; "
                      "<=6/64 considered near-duplicate-ish, <=12 weakly similar",
            "comparisons": len(pair_stats),
            "min_hamming_over_all_comparisons": int(min(all_min)) if all_min else None,
            "comparisons_with_min_hamming_le_6": int(sum(1 for d in all_min if d <= 6)),
            "comparisons_with_min_hamming_le_12": int(sum(1 for d in all_min if d <= 12)),
        },
        "interpretation": (
            "If all_group_sizes_multiple_of_6 and all_groups_whole_family_multiples hold, every "
            "6-row source family lies entirely inside one official split; project splits equal "
            "official splits, so no true source family crosses train/validation/test. Same-caption "
            "cross-split rows are caption collisions between different families; the dHash check "
            "tests whether any such pair is actually near-duplicate content."),
    }
    (PHASE2 / "family_structure_and_neardup.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
