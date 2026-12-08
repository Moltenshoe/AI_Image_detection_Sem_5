"""Phase 5 — Block 4 Error Analysis, Generator-Wise Analysis & Efficiency Profiling."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from src.ae.benchmark import measure_macs_and_flops
from src.experiments.config import ExperimentConfig
from src.rgb.input_contract import INPUT_CHANNELS, resolve_input_kind
from src.training.models import LightGBMClassifierWrapper


def _series_summary(values: np.ndarray) -> Dict[str, Any]:
    if values.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75)),
    }


def analyze_real_vs_ai(df: pd.DataFrame, threshold: float) -> Dict[str, Any]:
    """Compute per-class (Real vs AI) score distributions and error rates."""
    out: Dict[str, Any] = {}
    for cls_val, cls_name in ((0, "real"), (1, "ai")):
        sub = df[df["label_a"] == cls_val]
        scores = sub["score"].to_numpy(dtype=np.float64)
        preds = (scores >= float(threshold)).astype(np.int64)
        correct = int((preds == cls_val).sum())
        total = int(len(sub))
        out[cls_name] = {
            "count": total,
            "accuracy": float(correct / max(total, 1)),
            "error_rate": float((total - correct) / max(total, 1)),
            "score_stats": _series_summary(scores),
        }
    return out


def analyze_by_generator(df: pd.DataFrame, threshold: float) -> List[Dict[str, Any]]:
    """Compute per-generator performance, including Real-vs-Generator ROC-AUC & PR-AUC."""
    real_sub = df[df["label_a"] == 0]
    records: List[Dict[str, Any]] = []

    for gen_name, grp in df.groupby("generator_name", sort=True):
        scores = grp["score"].to_numpy(dtype=np.float64)
        labels = grp["label_a"].to_numpy(dtype=np.int64)
        preds = (scores >= float(threshold)).astype(np.int64)
        acc = float((preds == labels).mean()) if len(labels) > 0 else float("nan")

        roc_vs_real = float("nan")
        pr_vs_real = float("nan")
        if int(labels[0]) == 1 and len(real_sub) > 0:
            comb_y = np.concatenate([real_sub["label_a"].to_numpy(dtype=np.int64), labels])
            comb_s = np.concatenate([real_sub["score"].to_numpy(dtype=np.float64), scores])
            if len(np.unique(comb_y)) >= 2:
                roc_vs_real = float(roc_auc_score(comb_y, comb_s))
                pr_vs_real = float(average_precision_score(comb_y, comb_s))

        records.append({
            "generator_name": str(gen_name),
            "label_a": int(labels[0]) if len(labels) > 0 else -1,
            "count": int(len(grp)),
            "accuracy": acc,
            "mean_score": float(np.mean(scores)) if len(scores) > 0 else float("nan"),
            "roc_auc_vs_real": roc_vs_real,
            "pr_auc_vs_real": pr_vs_real,
        })
    return records


def analyze_errors(df: pd.DataFrame, threshold: float, top_k: int = 25) -> Dict[str, Any]:
    """Inspect highest-confidence False Positives and False Negatives."""
    work = df.copy()
    work["pred"] = (work["score"] >= float(threshold)).astype(np.int64)
    fp_df = work[(work["label_a"] == 0) & (work["pred"] == 1)].sort_values("score", ascending=False)
    fn_df = work[(work["label_a"] == 1) & (work["pred"] == 0)].sort_values("score", ascending=True)

    cols = [c for c in ("sample_idx", "image_id", "label_a", "label_b", "generator_name", "score") if c in work.columns]
    return {
        "false_positive_count": int(len(fp_df)),
        "false_negative_count": int(len(fn_df)),
        "top_false_positives": fp_df[cols].head(top_k).to_dict(orient="records"),
        "top_false_negatives": fn_df[cols].head(top_k).to_dict(orient="records"),
    }


def measure_model_efficiency(
    model: Any,
    config: ExperimentConfig,
    checkpoint_path: str,
    input_dim: Optional[int] = None,
    device: Optional[torch.device] = None,
    num_warmup: int = 5,
    num_iters: int = 20,
) -> Dict[str, Any]:
    """Measure parameter count, checkpoint size, MACs/FLOPs, and inference latency."""
    ckpt_size_mb = (
        round(os.path.getsize(checkpoint_path) / (1024 ** 2), 4)
        if os.path.isfile(checkpoint_path)
        else float("nan")
    )

    if not isinstance(model, nn.Module) and hasattr(model, "predict_proba"):
        inner = getattr(model, "model", model)
        if hasattr(inner, "n_estimators"):
            n_params = int(inner.n_estimators)
        elif hasattr(inner, "tree_count_"):
            n_params = int(inner.tree_count_)
        elif hasattr(inner, "coef_"):
            n_params = int(inner.coef_.size + getattr(inner, "intercept_", np.zeros(1)).size)
        else:
            n_params = 1
        d = int(input_dim or 111)
        X_dummy = np.zeros((32, d), dtype=np.float32)
        for _ in range(num_warmup):
            _ = model.predict_proba(X_dummy)
        times_ms: List[float] = []
        for _ in range(num_iters):
            t0 = time.perf_counter()
            _ = model.predict_proba(X_dummy)
            times_ms.append((time.perf_counter() - t0) * 1000.0 / 32.0)
        mean_ms = float(np.mean(times_ms))
        return {
            "params_total": n_params,
            "params_trainable": n_params,
            "checkpoint_size_mb": ckpt_size_mb,
            "macs": None,
            "flops": None,
            "inference_ms_per_img": round(mean_ms, 4),
            "throughput_img_per_sec": round(1000.0 / max(mean_ms, 1e-9), 2),
            "device": "cpu",
        }

    assert isinstance(model, nn.Module)
    dev = device or next(model.parameters()).device
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if config.pipeline == "forensic":
        d = int(input_dim or getattr(model, "input_dim", 111))
        sample_inp = torch.zeros((1, d), dtype=torch.float32, device=dev)
        batch_inp = torch.zeros((32, d), dtype=torch.float32, device=dev)
    else:
        input_kind = resolve_input_kind(config.feature_representation)
        c = INPUT_CHANNELS[input_kind]
        r = config.resolution
        sample_inp = torch.zeros((1, c, r, r), dtype=torch.float32, device=dev)
        batch_inp = torch.zeros((8, c, r, r), dtype=torch.float32, device=dev)

    mac_info = measure_macs_and_flops(model, sample_inp)
    model.eval()
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(batch_inp)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times_ms = []
        bs = batch_inp.size(0)
        for _ in range(num_iters):
            t0 = time.perf_counter()
            _ = model(batch_inp)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0 / bs)

    mean_ms = float(np.mean(times_ms))
    return {
        "params_total": int(total_params),
        "params_trainable": int(trainable_params),
        "checkpoint_size_mb": ckpt_size_mb,
        "macs": mac_info["macs"],
        "flops": mac_info["flops"],
        "inference_ms_per_img": round(mean_ms, 4),
        "throughput_img_per_sec": round(1000.0 / max(mean_ms, 1e-9), 2),
        "device": str(dev),
    }
