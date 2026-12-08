"""Phase 2.6 — Inference-only robustness diagnostics (read-only).

Models: rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100 (best),
        rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100 (best lightweight),
        rgb_v2_mobilenet_v3_small_rgb_r256_f100 (RGB-only contrast).
Subset: 4,500 test rows (2,250 Real + 450 per generator), seed 42.

Transforms are applied to the ORIGINAL decoded image BEFORE canonical
preprocessing; PiD is recomputed after the transform at the experiment
resolution (never stale). Identical transforms for real and AI images.
Frozen thresholds are reused untouched; results are never used for tuning.

Writes only under audit/phase2/.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_common import (  # noqa: E402
    PHASE2, ShardReader, canonical_prepare, load_model, load_split_rows,
    independent_metrics, predict_probs,
)

IMG = Image.Image


def t_jpeg(q: int) -> Callable[[IMG], IMG]:
    def f(img: IMG) -> IMG:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return f


def t_downscale_upscale(img: IMG) -> IMG:
    w, h = img.size
    return img.resize((max(w // 2, 8), max(h // 2, 8)), Image.BILINEAR).resize((w, h), Image.BILINEAR)


def t_alt_resample(img: IMG) -> IMG:
    w, h = img.size
    return img.resize((int(w * 0.8), int(h * 0.8)), Image.BICUBIC).resize((w, h), Image.BICUBIC)


def t_blur(img: IMG) -> IMG:
    return img.filter(ImageFilter_Gaussian())


def ImageFilter_Gaussian():
    from PIL import ImageFilter
    return ImageFilter.GaussianBlur(radius=1.0)


def t_noise(img: IMG) -> IMG:
    a = np.asarray(img, dtype=np.float32)
    rng = np.random.RandomState(42)
    a = a + rng.normal(0.0, 5.0, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def t_brightness_contrast(img: IMG) -> IMG:
    img = ImageEnhance.Brightness(img).enhance(1.10)
    return ImageEnhance.Contrast(img).enhance(0.95)


TRANSFORMS: Dict[str, Callable[[IMG], IMG]] = {
    "baseline": lambda x: x,
    "jpeg_q95": t_jpeg(95),
    "jpeg_q85": t_jpeg(85),
    "jpeg_q75": t_jpeg(75),
    "jpeg_q50": t_jpeg(50),
    "downscale_upscale_half": t_downscale_upscale,
    "blur_r1": t_blur,
    "noise_sigma5": t_noise,
    "brightness_1.1_contrast_0.95": t_brightness_contrast,
    "alt_resample_bicubic_0.8": t_alt_resample,
}


def sample_rows(rows: pd.DataFrame, n_real: int, n_per_gen: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    parts = []
    real = rows[rows["label_a"] == 0]
    parts.append(real.iloc[np.sort(rng.choice(len(real), n_real, replace=False))])
    for gen in ["SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"]:
        pool = rows[rows["generator_name"] == gen]
        parts.append(pool.iloc[np.sort(rng.choice(len(pool), n_per_gen, replace=False))])
    return pd.concat(parts).sort_values("sample_idx").reset_index(drop=True)


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = ShardReader()
    test = load_split_rows("test")
    sub = sample_rows(test, 2250, 450, seed=42).reset_index(drop=True)
    n = len(sub)
    y = sub["label_a"].to_numpy(dtype=np.int64)

    experiments = [
        ("rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100", True),
        ("rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100", True),
        ("rgb_v2_mobilenet_v3_small_rgb_r256_f100", False),
    ]

    results: Dict[str, Any] = {
        "subset": {"n": n, "real": 2250, "ai": 2250, "seed": 42},
        "transforms": {k: v.__doc__ or k for k, v in TRANSFORMS.items()},
        "models": {},
    }

    for exp_id, is_pid in experiments:
        model, cfg, thr = load_model(exp_id, device)
        res = int(cfg.resolution)
        assert (cfg.feature_representation["input"] == "rgb_pid") == is_pid
        out: Dict[str, Any] = {"threshold": thr, "n": n, "conditions": {}}
        t_start = time.time()
        for cond_name, tf in TRANSFORMS.items():
            probs: List[np.ndarray] = []
            batch: List[torch.Tensor] = []
            for i in range(n):
                row = sub.iloc[i]
                raw = reader.get_bytes(str(row["source_file"]), int(row["source_row"]))
                rgb, pid = canonical_prepare(raw, res, transform=tf)
                x = torch.cat([rgb, pid], dim=0) if is_pid else rgb
                batch.append(x)
                if len(batch) == 32 or i == n - 1:
                    probs.append(predict_probs(model, torch.stack(batch), device))
                    batch = []
            s = np.concatenate(probs)
            m = independent_metrics(y, s, thr)
            out["conditions"][cond_name] = m
            print(f"{exp_id[:40]:40s} {cond_name:28s} "
                  f"ROC-AUC={m['roc_auc']:.4f} bal={m['balanced_accuracy']:.4f}", flush=True)
        base = out["conditions"]["baseline"]["roc_auc"]
        for cond_name in TRANSFORMS:
            out["conditions"][cond_name]["delta_roc_auc_vs_baseline"] = (
                out["conditions"][cond_name]["roc_auc"] - base)
            out["conditions"][cond_name]["delta_f1_vs_baseline"] = (
                out["conditions"][cond_name]["f1_score"]
                - out["conditions"]["baseline"]["f1_score"])
        out["total_seconds"] = round(time.time() - t_start, 1)
        results["models"][exp_id] = out

    (PHASE2 / "robustness_results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    print("saved robustness_results.json")


if __name__ == "__main__":
    main()
