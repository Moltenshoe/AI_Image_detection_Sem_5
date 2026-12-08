"""Phase 4 Investigation A — caption-group & split integrity (read-only, metadata only).

Reads ONLY metadata columns (Caption, Label_A, Label_B) from the raw Defactify
parquet shards (no image bytes in this pass) and verifies:

  1. The 6-row caption-group structure (1 real + 5 generated).
  2. Whether complete groups stay inside one split.
  3. Whether captions cross train/validation/test boundaries.

Raw data is never modified. Diagnostic outputs go to outputs/phase4_diagnostics/.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from collections import Counter, defaultdict

import pyarrow.parquet as pq

RAW_DIR = "data/defactify/data"
OUT_DIR = "outputs/phase4_diagnostics"
EXPECTED_PATTERN_A = [0, 1, 1, 1, 1, 1]
EXPECTED_PATTERN_B = [0, 1, 2, 3, 4, 5]


def split_of(path: str) -> str:
    name = os.path.basename(path)
    return name.split("-")[0]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.parquet")))

    rows = []  # (split, file, row_idx_global_in_file, caption, la, lb)
    for f in files:
        t = pq.read_table(f, columns=["Caption", "Label_A", "Label_B"])
        sp = split_of(f)
        caps = t.column("Caption").to_pylist()
        la = t.column("Label_A").to_pylist()
        lb = t.column("Label_B").to_pylist()
        for i, (c, a, b) in enumerate(zip(caps, la, lb)):
            rows.append((sp, os.path.basename(f), i, c, int(a), int(b)))
        print(f"{os.path.basename(f)}: {len(caps)} rows", flush=True)

    total = len(rows)
    print(f"\ntotal rows: {total}")

    # ---- 1. group structure: consecutive rows of 6 sharing one caption ----
    # NOTE: test shards hold 5625 rows each (45,000/8; 5625 % 6 == 3), so 6-row
    # groups cross FILE boundaries. Grouping must be per-split globally
    # (files in sorted order, rows in stored order), like the dataset loader does.
    groups = {}  # gid -> dict
    bad_pattern_a = bad_pattern_b = bad_caption = 0
    multi_split_files = 0
    by_split = defaultdict(list)
    for r in rows:
        by_split[r[0]].append(r)
    for sp, sr in by_split.items():
        files_in_split = {r[1] for r in sr}
        for fname in files_in_split:
            if len({r[0] for r in by_split[sp] if r[1] == fname}) > 1:
                multi_split_files += 1

    gids = []
    for sp, sr in sorted(by_split.items()):
        sr = sorted(sr, key=lambda r: (r[1], r[2]))
        n = len(sr)
        for g0 in range(0, n, 6):
            chunk = sr[g0:g0 + 6]
            gid = f"{sp}#g{g0 // 6}"
            gids.extend([gid] * len(chunk))
            if len(chunk) < 6:
                groups[gid] = {"complete": False, "split": chunk[0][0], "caption": chunk[0][3],
                               "members": [(r[1], r[2]) for r in chunk]}
                continue
            caps6 = {r[3] for r in chunk}
            if len(caps6) != 1:
                bad_caption += 1
            if [r[4] for r in chunk] != EXPECTED_PATTERN_A:
                bad_pattern_a += 1
            if [r[5] for r in chunk] != EXPECTED_PATTERN_B:
                bad_pattern_b += 1
            groups[gid] = {"complete": True, "split": chunk[0][0], "caption": chunk[0][3],
                           "members": [(r[1], r[2]) for r in chunk]}

    complete = sum(1 for g in groups.values() if g["complete"])
    incomplete_g = len(groups) - complete

    print(f"groups total: {len(groups)} | complete: {complete} | incomplete: {incomplete_g}")
    print(f"groups w/ non-unique caption inside 6 rows: {bad_caption}")
    print(f"groups w/ Label_A pattern != {EXPECTED_PATTERN_A}: {bad_pattern_a}")
    print(f"groups w/ Label_B pattern != {EXPECTED_PATTERN_B}: {bad_pattern_b}")
    print(f"files mixing >1 split: {multi_split_files}")

    # ---- 2/3. caption crossing splits (caption text; refined later w/ image hashes) ----
    cap_split = defaultdict(set)
    cap_gid = defaultdict(list)
    for gid, g in groups.items():
        cap_split[g["caption"]].add(g["split"])
        cap_gid[g["caption"]].append(gid)

    crossing_caps = {c: s for c, s in cap_split.items() if len(s) > 1}
    crossing_groups = sum(len(cap_gid[c]) for c in crossing_caps)
    dup_caption_groups = sum(1 for c, gs in cap_gid.items() if len(gs) > 1)
    print(f"unique captions: {len(cap_split)}")
    print(f"captions appearing in >1 group (same split or not): {dup_caption_groups}")
    print(f"captions crossing >1 split: {len(crossing_caps)} | involved groups: {crossing_groups}")

    # group split crossing (a group itself spanning splits is impossible by construction
    # of split-specific files; the real risk is the same caption/image in multiple splits)
    groups_per_split = Counter(g["split"] for g in groups.values())
    print(f"groups per split: {dict(groups_per_split)}")

    # sample of crossing captions
    samples = []
    for c, s in list(crossing_caps.items())[:10]:
        samples.append({"caption": c[:80], "splits": sorted(s), "gids": cap_gid[c]})
    out = {
        "total_rows": total,
        "groups_total": len(groups),
        "groups_complete": complete,
        "groups_incomplete": incomplete_g,
        "bad_caption_groups": bad_caption,
        "bad_label_a_pattern_groups": bad_pattern_a,
        "bad_label_b_pattern_groups": bad_pattern_b,
        "unique_captions": len(cap_split),
        "captions_in_multiple_groups": dup_caption_groups,
        "captions_crossing_splits": len(crossing_caps),
        "groups_involved_in_crossing_captions": crossing_groups,
        "groups_per_split": dict(groups_per_split),
        "crossing_caption_samples": samples,
    }
    with open(os.path.join(OUT_DIR, "inv_a_structure.json"), "w") as f:
        json.dump(out, f, indent=2)

    # persist group table for later joins (gid, split, caption_hash, members)
    with open(os.path.join(OUT_DIR, "inv_a_groups.csv"), "w") as f:
        f.write("gid,split,caption_sha1,complete\n")
        for gid, g in sorted(groups.items()):
            ch = hashlib.sha1(g["caption"].encode()).hexdigest()[:16]
            f.write(f"{gid},{g['split']},{ch},{int(g['complete'])}\n")
    print(f"\nwrote {OUT_DIR}/inv_a_structure.json and inv_a_groups.csv")


if __name__ == "__main__":
    main()