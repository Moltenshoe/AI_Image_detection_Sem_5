"""Phase 2.3 / 2.5 — Metadata-only shortcut diagnostic (read-only).

Question: can the authenticity label be predicted WITHOUT image pixels, from
metadata that exists in the dataset/pipeline? Diagnostic only — none of these
features ever entered the RGB v2 models (verified separately in the code audit).

Feature sets (fitted on TRAIN rows, evaluated on TEST rows):
  A dims          : original width/height, aspect ratio, pixel count, crop kept fraction
  B file_comp     : encoded file size, JPEG quality estimate, quant-table sums,
                    progressive flag, component count
  C caption_text  : caption length in chars/words (text is NOT a model input)
  D ordering      : sample_idx (manifest ordering)
  E all_of_above  : A+B+C+D
  F label_proxy   : generator_name — DIRECT LABEL LEAKAGE reference (expected ~1.0,
                    demonstrates metadata *can* trivially encode the label; it is
                    forbidden as a model input)

Writes only under audit/phase2/.
"""

from __future__ import annotations

import glob
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[4]
MAN = PROJECT_ROOT / "outputs" / "data_integrity" / "deduplicated_split_v1"
RAW_DIR = PROJECT_ROOT / "data" / "defactify" / "data"
PHASE2 = PROJECT_ROOT / "outputs" / "rgb_v2_final_evaluation_v1" / "audit" / "phase2"

STD_LUMA_QT = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)


def jpeg_quality_est(qt: List[int]) -> float:
    a = np.asarray(qt[:64], dtype=np.float64)
    if a.size < 64:
        return float("nan")
    ratios = np.where(a <= STD_LUMA_QT, 5000.0 / np.maximum(a, 1.0),
                      200.0 - a * 200.0 / STD_LUMA_QT)
    q = np.median(ratios)
    return float(np.clip(q, 1.0, 100.0))


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)

    man = pd.read_parquet(MAN / "all_samples.parquet")
    exc = pd.read_parquet(MAN / "excluded_samples.parquet", columns=["split", "sample_idx"])
    exc_set = set(zip(exc["split"].astype(str), exc["sample_idx"].astype(int)))
    man["retained"] = [(s, int(i)) not in exc_set for s, i in
                       zip(man["split"], man["sample_idx"])]
    man = man[man["retained"] & man["split"].isin(["train", "test"])].copy()

    # captions (metadata join by source row)
    cap_map: Dict[tuple, str] = {}
    for sf in man["source_file"].unique():
        caps = pq.ParquetFile(RAW_DIR / sf).read(columns=["Caption"]).column("Caption").to_pylist()
        for i, c in enumerate(caps):
            cap_map[(sf, i)] = c
    man["caption"] = [cap_map[(sf, int(r))] for sf, r in
                      zip(man["source_file"], man["source_row"])]

    # ---- scan encoded bytes for file/container features (no pixel use) ----
    feats: Dict[tuple, Dict[str, Any]] = {}
    for sf, grp in man.groupby("source_file"):
        pf = pq.ParquetFile(RAW_DIR / sf)
        offsets = np.cumsum([0] + [pf.metadata.row_group(i).num_rows
                                   for i in range(pf.metadata.num_row_groups)])
        by_rg: Dict[int, List[int]] = {}
        for r in grp["source_row"].astype(int):
            rg = int(np.searchsorted(offsets, r, side="right") - 1)
            by_rg.setdefault(rg, []).append(r)
        for rg, rowlist in by_rg.items():
            col = pf.read_row_group(rg, columns=["Image"]).column("Image").to_pylist()
            base = int(offsets[rg])
            for r in rowlist:
                b = col[r - base]["bytes"]
                f = {"file_size_bytes": float(len(b))}
                try:
                    img = Image.open(io.BytesIO(b))
                    f["width"] = float(img.size[0])
                    f["height"] = float(img.size[1])
                    f["progressive"] = float("progression" in (img.info or {}))
                    f["n_components"] = float(getattr(img, "mode", "").__len__() if False else
                                              len(img.getbands()))
                    qt = getattr(img, "quantization", {}) or {}
                    f["qt0_sum"] = float(sum(qt.get(0, [])))
                    f["qt1_sum"] = float(sum(qt.get(1, [])))
                    f["n_qtables"] = float(len(qt))
                    f["jpeg_quality_est"] = jpeg_quality_est(qt.get(0, []))
                except Exception:
                    for k in ("width", "height", "progressive", "n_components",
                              "qt0_sum", "qt1_sum", "n_qtables", "jpeg_quality_est"):
                        f[k] = float("nan")
                feats[(sf, r)] = f

    for k in ("width", "height", "progressive", "n_components", "file_size_bytes",
              "qt0_sum", "qt1_sum", "n_qtables", "jpeg_quality_est"):
        man[k] = [feats.get((sf, int(r)), {}).get(k, float("nan")) for sf, r in
                  zip(man["source_file"], man["source_row"])]
    man["aspect_ratio"] = man["width"] / man["height"]
    man["log_pixels"] = np.log1p(man["width"] * man["height"])
    man["crop_kept_frac"] = (np.minimum(man["width"], man["height"])
                             / np.maximum(man["width"], man["height"]))
    man["caption_len_chars"] = man["caption"].astype(str).str.len().astype(float)
    man["caption_len_words"] = man["caption"].astype(str).str.split().str.len().astype(float)
    man["sample_idx_f"] = man["sample_idx"].astype(float)
    man["label"] = man["label_a"].astype(int)

    SETS = {
        "A_dims": ["width", "height", "aspect_ratio", "log_pixels", "crop_kept_frac"],
        "B_file_comp": ["file_size_bytes", "jpeg_quality_est", "qt0_sum", "qt1_sum",
                        "n_qtables", "progressive", "n_components"],
        "C_caption_text": ["caption_len_chars", "caption_len_words"],
        "D_ordering": ["sample_idx_f"],
        "E_all_metadata": ["width", "height", "aspect_ratio", "log_pixels", "crop_kept_frac",
                           "file_size_bytes", "jpeg_quality_est", "qt0_sum", "qt1_sum",
                           "n_qtables", "progressive", "n_components",
                           "caption_len_chars", "caption_len_words", "sample_idx_f"],
        "F_label_proxy_generator": ["generator_name"],
    }

    tr = man[man["split"] == "train"]
    te = man[man["split"] == "test"]

    # class-wise feature stats + single-feature AUCs
    stat_rows = []
    for col in SETS["E_all_metadata"] + ["jpeg_quality_est"]:
        if col not in man.columns:
            continue
        a = pd.to_numeric(tr[col], errors="coerce")
        vals_tr = tr[[col, "label"]].copy()
        vals_tr[col] = pd.to_numeric(vals_tr[col], errors="coerce")
        m = vals_tr.dropna()
        if m.empty:
            continue
        auc = float(roc_auc_score(m["label"], m[col])) if m["label"].nunique() > 1 else float("nan")
        stat_rows.append({
            "feature": col,
            "train_real_mean": float(m[m['label'] == 0][col].mean()),
            "train_ai_mean": float(m[m['label'] == 1][col].mean()),
            "train_real_std": float(m[m['label'] == 0][col].std()),
            "train_ai_std": float(m[m['label'] == 1][col].std()),
            "single_feature_auc_train": auc,
        })
    pd.DataFrame(stat_rows).to_csv(PHASE2 / "metadata_feature_stats.csv", index=False)

    def eval_set(name: str, cols: List[str]) -> List[Dict[str, Any]]:
        out = []
        if name == "F_label_proxy_generator":
            Xtr = pd.get_dummies(tr[cols], drop_first=False).to_numpy()
            Xte = pd.get_dummies(te[cols], drop_first=False).reindex(
                columns=pd.get_dummies(tr[cols], drop_first=False).columns,
                fill_value=0).to_numpy()
        else:
            Xtr = tr[cols].to_numpy(dtype=np.float64)
            Xte = te[cols].to_numpy(dtype=np.float64)
        ytr = tr["label"].to_numpy()
        yte = te["label"].to_numpy()
        models = {
            "logreg": LogisticRegression(max_iter=2000),
            "tree_depth3": DecisionTreeClassifier(max_depth=3, random_state=42),
            "forest_d8_100": RandomForestClassifier(
                n_estimators=100, max_depth=8, n_jobs=2, random_state=42),
        }
        for mname, mdl in models.items():
            mdl.fit(Xtr, ytr)
            p = mdl.predict_proba(Xte)[:, 1]
            pred = (p >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
            out.append({
                "feature_set": name, "classifier": mname,
                "accuracy": float((pred == yte).mean()),
                "balanced_accuracy": float(((tp / max(tp + fn, 1)) + (tn / max(tn + fp, 1))) / 2),
                "roc_auc": float(roc_auc_score(yte, p)),
                "average_precision": float(average_precision_score(yte, p)),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                "n_train": int(len(ytr)), "n_test": int(len(yte)),
            })
        return out

    results: List[Dict[str, Any]] = []
    for name, cols in SETS.items():
        results.extend(eval_set(name, cols))
    res_df = pd.DataFrame(results)
    res_df.to_csv(PHASE2 / "metadata_shortcut_results.csv", index=False)

    summary = {
        "rows": {"train": int(len(tr)), "test": int(len(te))},
        "results": results,
        "note": "F_label_proxy_generator is DIRECT label leakage by construction (generator "
                "identity IS the label); it is a sanity reference, never a model input. "
                "Sets A-E contain no direct label fields and are the diagnostic classifiers.",
    }
    (PHASE2 / "metadata_shortcut_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
