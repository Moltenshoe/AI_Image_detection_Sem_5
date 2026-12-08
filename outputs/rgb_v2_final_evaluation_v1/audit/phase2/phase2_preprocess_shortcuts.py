"""Phase 2.5 — Preprocessing-shortcut diagnostics (read-only).

Question: after canonical Block 1 preprocessing (centered square crop +
cv2.INTER_AREA resize to 256), do simple pixel statistics separate real from AI?
If yes, the models can reach high scores from resampling/crop signatures alone.

Sample: fixed-seed stratified subsets (6,000 train + 6,000 test, balanced
2,500/2,500-ish per split, seed 42). Images are decoded from the RAW dataset
shards (read-only) and preprocessed with the project's own `preprocess()`.

Features (pixel-only, computed on the preprocessed 256x256 uint8 image):
  ch0/1/2 mean & std, luminance std/skew, FFT high-frequency energy ratio,
  Laplacian variance, Sobel gradient mean, 8x8 JPEG-blockiness, total variation,
  down-up interpolation residual energy, radial-spectrum centroid.
Metadata features (dims) are included as a SEPARATE feature set for contrast only.

Writes only under audit/phase2/.
"""

from __future__ import annotations

import glob
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[4]
MAN = PROJECT_ROOT / "outputs" / "data_integrity" / "deduplicated_split_v1"
RAW_DIR = PROJECT_ROOT / "data" / "defactify" / "data"
PHASE2 = PROJECT_ROOT / "outputs" / "rgb_v2_final_evaluation_v1" / "audit" / "phase2"

import sys
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.preprocessing import preprocess  # noqa: E402  (canonical Block 1)


def pixel_features(arr: np.ndarray) -> Dict[str, float]:
    img = arr.astype(np.float64)
    f: Dict[str, float] = {}
    for c, name in enumerate("RGB"):
        f[f"mean_{name}"] = float(img[:, :, c].mean())
        f[f"std_{name}"] = float(img[:, :, c].std())
    lum = img.mean(axis=2)
    f["lum_std"] = float(lum.std())
    m = lum.mean(); s = lum.std() + 1e-9
    f["lum_skew"] = float(((lum - m) ** 3).mean() / s ** 3)

    # FFT high-frequency energy ratio
    win = np.outer(np.hanning(lum.shape[0]), np.hanning(lum.shape[1]))
    F = np.fft.fftshift(np.fft.fft2((lum - m) * win))
    P = np.abs(F) ** 2
    yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
    r = np.sqrt((yy - lum.shape[0] / 2) ** 2 + (xx - lum.shape[1] / 2) ** 2)
    rmax = lum.shape[0] / 2
    f["hf_energy_ratio"] = float(P[r > rmax / 2].sum() / (P.sum() + 1e-9))
    f["radial_centroid"] = float((P * r).sum() / (P.sum() + 1e-9) / rmax)

    lap = cv2.Laplacian(lum, cv2.CV_64F)
    f["laplacian_var"] = float(lap.var())
    gx = cv2.Sobel(lum, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_64F, 0, 1, ksize=3)
    f["sobel_mean"] = float(np.sqrt(gx ** 2 + gy ** 2).mean())
    f["total_variation"] = float(np.abs(np.diff(lum, axis=0)).mean()
                                 + np.abs(np.diff(lum, axis=1)).mean())

    # 8x8 blockiness (JPEG grid discontinuity)
    d_h = np.abs(np.diff(lum, axis=1))
    cols = np.arange(d_h.shape[1]) + 1
    b_h = d_h[:, cols % 8 == 0].mean() if (cols % 8 == 0).any() else 0.0
    nb_h = d_h[:, cols % 8 != 0].mean()
    d_v = np.abs(np.diff(lum, axis=0))
    rows = np.arange(d_v.shape[0]) + 1
    b_v = d_v[rows % 8 == 0].mean() if (rows % 8 == 0).any() else 0.0
    nb_v = d_v[rows % 8 != 0].mean()
    f["blockiness"] = float((b_h + b_v) - (nb_h + nb_v))

    # down-up interpolation residual energy (resampling signature)
    small = cv2.resize(lum, (lum.shape[1] // 2, lum.shape[0] // 2),
                       interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (lum.shape[1], lum.shape[0]), interpolation=cv2.INTER_LINEAR)
    f["interp_residual"] = float(np.abs(lum - up).mean())
    return f


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    man = pd.read_parquet(MAN / "all_samples.parquet")
    exc = pd.read_parquet(MAN / "excluded_samples.parquet", columns=["split", "sample_idx"])
    exc_set = set(zip(exc["split"].astype(str), exc["sample_idx"].astype(int)))
    man["retained"] = [(s, int(i)) not in exc_set for s, i in
                       zip(man["split"], man["sample_idx"])]
    man = man[man["retained"] & man["split"].isin(["train", "test"])].copy()

    def sample_split(split: str, per_class: int) -> pd.DataFrame:
        sub = man[man["split"] == split]
        parts = []
        for lab in (0, 1):
            pool = sub[sub["label_a"] == lab]
            idx = rng.choice(len(pool), size=per_class, replace=False)
            parts.append(pool.iloc[np.sort(idx)])
        return pd.concat(parts).sample(frac=1.0, random_state=42)

    tr = sample_split("train", 3000)
    te = sample_split("test", 3000)

    # decode + canonical preprocess + features
    def featurize(df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for sf, grp in df.groupby("source_file"):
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
                    arr = np.array(preprocess(b), dtype=np.uint8)
                    f = pixel_features(arr)
                    f["label"] = int(grp[grp["source_row"] == r]["label_a"].iloc[0])
                    f["generator_name"] = str(
                        grp[grp["source_row"] == r]["generator_name"].iloc[0])
                    img0 = Image.open(io.BytesIO(b))
                    f["orig_w"], f["orig_h"] = float(img0.size[0]), float(img0.size[1])
                    f["aspect_ratio"] = f["orig_w"] / f["orig_h"]
                    rows.append(f)
        return pd.DataFrame(rows)

    trf = featurize(tr)
    tef = featurize(te)
    trf.to_csv(PHASE2 / "preprocess_features_train.csv", index=False)
    tef.to_csv(PHASE2 / "preprocess_features_test.csv", index=False)

    pixel_cols = [c for c in trf.columns if c not in
                  ("label", "generator_name", "orig_w", "orig_h", "aspect_ratio")]
    meta_cols = ["orig_w", "orig_h", "aspect_ratio"]

    stat_rows = []
    for col in pixel_cols + meta_cols:
        auc = float(roc_auc_score(trf["label"], trf[col]))
        stat_rows.append({
            "feature": col,
            "real_mean": float(trf[trf['label'] == 0][col].mean()),
            "ai_mean": float(trf[trf['label'] == 1][col].mean()),
            "single_feature_auc_train": auc,
        })
    pd.DataFrame(stat_rows).to_csv(PHASE2 / "preprocess_feature_stats.csv", index=False)

    def eval_set(name: str, cols: List[str]) -> List[Dict[str, Any]]:
        out = []
        Xtr = trf[cols].to_numpy(dtype=np.float64)
        Xte = tef[cols].to_numpy(dtype=np.float64)
        ytr = trf["label"].to_numpy()
        yte = tef["label"].to_numpy()
        for mname, mdl in {
            "logreg": LogisticRegression(max_iter=2000),
            "tree_depth3": DecisionTreeClassifier(max_depth=3, random_state=42),
            "forest_d8_100": RandomForestClassifier(
                n_estimators=100, max_depth=8, n_jobs=2, random_state=42),
        }.items():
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
            })
        return out

    results: List[Dict[str, Any]] = []
    for name, cols in (("P_pixel_stats", pixel_cols),
                       ("Q_metadata_dims", meta_cols),
                       ("R_pixel_plus_dims", pixel_cols + meta_cols)):
        results.extend(eval_set(name, cols))
    res_df = pd.DataFrame(results)
    res_df.to_csv(PHASE2 / "preprocess_shortcut_results.csv", index=False)

    summary = {
        "sample": {"train": int(len(trf)), "test": int(len(tef)),
                   "per_class_per_split": 3000, "seed": 42},
        "results": results,
    }
    (PHASE2 / "preprocess_shortcut_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
