"""Phase 2.2 — Source-family leakage audit (read-only).

Two family keys are used, with explicit provenance:

1. TRUE_SOURCE_FAMILY = f"{source_file}::{source_row // 6}" — exact for shards whose
   rows are stored in family-block order (verified for the official *train* shards:
   every 6 consecutive rows = 1 Real + the 5 generator variants sharing a caption).
   Not usable for shuffled shards (official test shards interleave families).

2. CAPTION_FAMILY = exact Caption string — dataset-wide, available for every row.
   Conservative: caption collisions merge unrelated families (9,884 unique captions
   for 16,000 true families), so family-overlap counts here are an UPPER bound.

Reads only; writes only under audit/phase2/.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUT = PROJECT_ROOT / "outputs" / "rgb_v2_final_evaluation_v1"
PHASE2 = OUT / "audit" / "phase2"
MAN = PROJECT_ROOT / "outputs" / "data_integrity" / "deduplicated_split_v1"
RAW_DIR = PROJECT_ROOT / "data" / "defactify" / "data"

G6 = ["Real", "SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"]


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)

    # ---- raw dataset rows (metadata columns only) ----
    frames = []
    for p in sorted(glob.glob(str(RAW_DIR / "*.parquet"))):
        t = pd.read_parquet(p, columns=["Caption", "Label_A", "Label_B"])
        t["source_file"] = Path(p).name
        frames.append(t)
    raw = pd.concat(frames, ignore_index=True)
    raw["official_split"] = raw["source_file"].str.split("-").str[0]
    raw["source_row"] = raw.groupby("source_file").cumcount()
    raw["caption_family"] = raw["Caption"].astype(str)
    raw["true_family"] = raw["source_file"] + "::" + (raw["source_row"] // 6).astype(str)

    # ---- manifests (already carry source_file/source_row — exact row linkage) ----
    man = pd.read_parquet(MAN / "all_samples.parquet")
    exc = pd.read_parquet(MAN / "excluded_samples.parquet", columns=["split", "sample_idx"])
    exc_set = set(zip(exc["split"].astype(str), exc["sample_idx"].astype(int)))
    man["retained"] = [(s, int(i)) not in exc_set for s, i in zip(man["split"], man["sample_idx"])]

    # captions keyed by (source_file, source_row) from raw shards
    cap_map = {(sf, int(r)): c for sf, r, c in
               zip(raw["source_file"], raw["source_row"], raw["caption_family"])}
    man["caption_family"] = [cap_map[(sf, int(r))] for sf, r in
                             zip(man["source_file"], man["source_row"])]
    man["true_family"] = man["source_file"] + "::" + (man["source_row"] // 6).astype(str)
    man["official_split"] = man["source_file"].str.split("-").str[0]
    la_map = {(sf, int(r)): int(la) for sf, r, la in
              zip(raw["source_file"], raw["source_row"], raw["Label_A"])}
    join_ok = bool(all(la_map[(sf, int(r))] == int(la) for sf, r, la in
                       zip(man["source_file"], man["source_row"], man["label_a"])))
    summary_join_note = ("manifest rows linked to raw rows by (source_file, source_row); "
                         f"Label_A agrees on all rows: {join_ok}")

    # ---- true-family structure (which shards are family-block ordered?) ----
    block_ok_shards: Dict[str, bool] = {}
    for sf, g in raw.groupby("source_file"):
        ok = True
        for _, b in g.groupby(g["source_row"] // 6):
            if sorted(b["Label_B"].tolist()) != [0, 1, 2, 3, 4, 5]:
                ok = False
                break
        block_ok_shards[sf] = ok

    ret = man[man["retained"]].copy()
    summary: Dict[str, Any] = {
        "manifest_join": summary_join_note,
        "total_rows": int(len(man)),
        "retained_rows": int(len(ret)),
        "true_family_block_order_by_shard": block_ok_shards,
        "true_families_total": int(raw["true_family"].nunique()),
        "caption_families_total": int(raw["caption_family"].nunique()),
        "caption_collision_note": "caption strings are reused across distinct source families "
                                  "(e.g. generic prompts), so caption families over-merge; "
                                  "counts below are upper bounds",
    }

    # ---- how the project splits map to official shards ----
    ct = pd.crosstab(man["source_file"], man["split"])
    summary["shard_vs_project_split"] = {
        sf: {k: int(v) for k, v in row.items() if v} for sf, row in ct.iterrows()}

    def spanning_stats(df: pd.DataFrame, key: str, tag: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        rows = []
        for fam, g in df.groupby(key):
            splits = sorted(g["split"].unique())
            rows.append((fam, splits, g))
        span_tt, span_tv, span_vt, span3 = [], [], [], []
        real_cross = 0
        gen_inconsistent = 0
        for fam, splits, g in rows:
            r_splits = set(g[g["label_a"] == 0]["split"].unique())
            g_splits = set(g[g["label_a"] == 1]["split"].unique())
            if len(g_splits) > 1 or (r_splits and g_splits and r_splits != g_splits):
                real_cross += 1
            if len(g_splits) > 1:
                gen_inconsistent += 1
            if {"train", "test"}.issubset(splits):
                span_tt.append((fam, g))
            if {"train", "validation"}.issubset(splits):
                span_tv.append((fam, g))
            if {"validation", "test"}.issubset(splits):
                span_vt.append((fam, g))
            if len(splits) == 3:
                span3.append((fam, g))
        out["families_total"] = len(rows)
        out["families_spanning_train_test"] = len(span_tt)
        out["families_spanning_train_validation"] = len(span_tv)
        out["families_spanning_validation_test"] = len(span_vt)
        out["families_spanning_all_three"] = len(span3)
        out["families_generator_variants_split_across_splits"] = gen_inconsistent
        out["families_real_vs_generated_split_mismatch"] = real_cross
        for name, lst in (("train_test", span_tt), ("train_validation", span_tv),
                          ("validation_test", span_vt)):
            tr = sum(int((g["split"] == "train").sum()) for _, g in lst)
            va = sum(int((g["split"] == "validation").sum()) for _, g in lst)
            te = sum(int((g["split"] == "test").sum()) for _, g in lst)
            out[f"rows_in_{name}_families"] = {"train": tr, "validation": va, "test": te}
        out["pct_rows_affected"] = {
            "train": round(100 * sum(int((g['split'] == 'train').sum()) for _, g in span_tt + span_tv)
                           / max(int((df['split'] == 'train').sum()), 1), 3),
            "validation": round(100 * sum(int((g['split'] == 'validation').sum()) for _, g in span_tv + span_vt)
                                / max(int((df['split'] == 'validation').sum()), 1), 3),
            "test": round(100 * sum(int((g['split'] == 'test').sum()) for _, g in span_tt + span_vt)
                          / max(int((df['split'] == 'test').sum()), 1), 3),
        }
        return out

    block_ok_files = [s for s, ok in block_ok_shards.items() if ok]
    summary["true_family_spanning"] = spanning_stats(
        ret[ret["source_file"].isin(block_ok_files)], "true_family", "true")
    summary["true_family_spanning"]["scope"] = (
        f"rows in family-block-ordered shards only ({len(block_ok_files)} shards: "
        f"{sorted(block_ok_files)[:4]}...)")
    summary["caption_family_spanning"] = spanning_stats(ret, "caption_family", "caption")

    # ---- family-level audit table (caption families) ----
    rows = []
    for fam, g in ret.groupby("caption_family"):
        rows.append({
            "caption_family": fam[:100],
            "n_rows_retained": int(len(g)),
            "n_true_families": int(g["true_family"].nunique()),
            "train_rows": int((g["split"] == "train").sum()),
            "validation_rows": int((g["split"] == "validation").sum()),
            "test_rows": int((g["split"] == "test").sum()),
            "splits": "|".join(sorted(g["split"].unique())),
            "real_splits": "|".join(sorted(g[g["label_a"] == 0]["split"].unique())),
            "gen_splits": "|".join(sorted(g[g["label_a"] == 1]["split"].unique())),
            "generators_per_split": ";".join(
                f"{s}:{sorted(g[g['split'] == s]['generator_name'].unique())}"
                for s in sorted(g["split"].unique())),
        })
    fam_df = pd.DataFrame(rows)
    fam_df.to_csv(PHASE2 / "family_audit_table.csv", index=False)
    spanning = fam_df[fam_df["splits"].str.contains(r"\|")]
    spanning.to_csv(PHASE2 / "family_spanning_detail.csv", index=False)

    # ---- ordering / index patterns ----
    idx_stats = {}
    for s in ("train", "validation", "test"):
        sub = ret[ret["split"] == s]
        idx_stats[s] = {
            "sample_idx_min": int(sub["sample_idx"].min()),
            "sample_idx_max": int(sub["sample_idx"].max()),
            "sample_idx_median": float(sub["sample_idx"].median()),
        }
    summary["index_ranges_per_split"] = idx_stats
    tr = ret[ret["split"] == "train"]["sample_idx"].to_numpy()
    te = ret[ret["split"] == "test"]["sample_idx"].to_numpy()
    both = np.concatenate([tr, te])
    y = np.concatenate([np.zeros(len(tr)), np.ones(len(te))])
    order = np.argsort(both, kind="mergesort")
    ranks = np.empty(len(both), dtype=np.float64)
    ranks[order] = np.arange(1, len(both) + 1)
    n1, n0 = len(te), len(tr)
    summary["sample_idx_separates_train_vs_test_auc"] = float(
        (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))

    # ---- group-disjoint feasibility (caption families) ----
    fam_sizes = ret.groupby("caption_family").size()
    summary["group_disjoint_feasibility"] = {
        "unit": "caption_family (upper-bound grouping) / true_family where recoverable (official train shards)",
        "caption_families_retained": int(ret["caption_family"].nunique()),
        "true_families_retained": int(ret["true_family"].nunique()),
        "rows_per_caption_family_dist": {str(k): int(v) for k, v in
                                         fam_sizes.value_counts().sort_index().head(10).items()},
        "class_ratio": "each true family = 1 real + 5 AI; keeping families whole preserves the "
                       "1:5 class ratio and the generator composition exactly",
        "generator_rows_retained": {k: int(v) for k, v in
                                    ret.groupby("generator_name").size().items()},
        "expected_70_15_15_rows": {
            "train": int(round(0.70 * len(ret))),
            "validation": int(round(0.15 * len(ret))),
            "test": int(round(0.15 * len(ret)))},
    }

    (PHASE2 / "family_audit_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
