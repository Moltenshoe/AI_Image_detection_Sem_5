"""Phase 2.4 B/D/E/F — PiD ablation diagnostics (read-only, inference-only).

Model: rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100 (paired model), plus
rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100 for the zero-PiD contrast on subset.

Subset: 6,000 test rows (3,000 Real + 600 per generator), seed 42 — fixed.
Conditions (identical RGB pixels; only the PiD channels change):
  normal        : RGB + true PiD (harness validation vs Phase-1 stored scores)
  zero_pid      : PiD channels = 0
  zero_ch0/1/2  : one PiD channel = 0 at a time
  permuted_pid  : PiD map of a different sample (subset permutation, seed 42)
  noise_pid     : per-channel Gaussian noise matching measured PiD statistics
Full-test run: zero-PiD on all 44,988 test rows for the paired model.

Seeds: subset selection 42, permutation 42, noise 42.
Writes only under audit/phase2/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_common import (  # noqa: E402
    OUT, PHASE2, ShardReader, canonical_prepare, load_model, load_split_rows,
    independent_metrics, predict_probs,
)


def build_subset(rows: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    parts = []
    real = rows[rows["label_a"] == 0]
    parts.append(real.iloc[np.sort(rng.choice(len(real), 3000, replace=False))])
    for gen in ["SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"]:
        pool = rows[rows["generator_name"] == gen]
        parts.append(pool.iloc[np.sort(rng.choice(len(pool), 600, replace=False))])
    return pd.concat(parts).sort_values("sample_idx").reset_index(drop=True)


def run_conditions(experiment_id: str, sub: pd.DataFrame, perm: np.ndarray,
                   reader: ShardReader, device: torch.device,
                   conditions: List[str], noise_mean: np.ndarray,
                   noise_std: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    n = len(sub)
    model, cfg, thr = load_model(experiment_id, device)
    assert cfg.feature_representation["input"] == "rgb_pid"
    res = int(cfg.resolution)
    probs: Dict[str, List[np.ndarray]] = {c: [] for c in conditions}
    y_all: List[int] = []
    batch_rgb: List[torch.Tensor] = []
    batch_pid: List[torch.Tensor] = []
    batch_pid_perm: List[torch.Tensor] = []
    batch_idx: List[int] = []

    def flush() -> None:
        nonlocal batch_rgb, batch_pid, batch_pid_perm, batch_idx
        if not batch_rgb:
            return
        rgb = torch.stack(batch_rgb)
        pid = torch.stack(batch_pid)
        pidp = torch.stack(batch_pid_perm)
        for cond in conditions:
            if cond == "normal":
                x = torch.cat([rgb, pid], dim=1)
            elif cond == "zero_pid":
                x = torch.cat([rgb, torch.zeros_like(pid)], dim=1)
            elif cond.startswith("zero_ch"):
                p = pid.clone()
                p[:, int(cond[-1])] = 0.0
                x = torch.cat([rgb, p], dim=1)
            elif cond == "permuted_pid":
                x = torch.cat([rgb, pidp], dim=1)
            elif cond == "noise_pid":
                noise = torch.zeros_like(pid)
                for j, idx in enumerate(batch_idx):
                    r = torch.Generator().manual_seed(100000 + int(idx))
                    noise[j] = torch.randn(pid.shape[1:], generator=r)
                noise = noise * noise_std[:, None, None] + noise_mean[:, None, None]
                x = torch.cat([rgb, noise], dim=1)
            probs[cond].append(predict_probs(model, x, device))
        batch_rgb, batch_pid, batch_pid_perm, batch_idx = [], [], [], []

    for i in range(n):
        row = sub.iloc[i]
        raw = reader.get_bytes(str(row["source_file"]), int(row["source_row"]))
        rgb, pid = canonical_prepare(raw, res)
        prow = sub.iloc[perm[i]]
        raw_p = reader.get_bytes(str(prow["source_file"]), int(prow["source_row"]))
        _, pid_p = canonical_prepare(raw_p, res)
        batch_rgb.append(rgb)
        batch_pid.append(pid)
        batch_pid_perm.append(pid_p)
        batch_idx.append(i)
        y_all.append(int(row["label_a"]))
        if len(batch_rgb) == 32 or i == n - 1:
            flush()
            if (i + 1) % 1600 == 0:
                print(f"  {experiment_id}: {i + 1}/{n}", flush=True)

    y = np.asarray(y_all, dtype=np.int64)
    out: Dict[str, Any] = {"threshold": thr, "n": n, "conditions": {}}
    for cond in conditions:
        s = np.concatenate(probs[cond])
        m = independent_metrics(y, s, thr)
        out["conditions"][cond] = m
    base = out["conditions"]["normal"]["roc_auc"]
    for cond in conditions:
        out["conditions"][cond]["delta_roc_auc_vs_normal"] = (
            out["conditions"][cond]["roc_auc"] - base)
    return out, y, np.concatenate(probs["normal"])


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = ShardReader()

    test = load_split_rows("test")
    sub = build_subset(test).reset_index(drop=True)
    n = len(sub)
    perm = np.random.RandomState(42).permutation(n)

    # ---- pre-pass: PiD channel statistics from the first 512 subset samples ----
    stats = []
    for i in range(512):
        row = sub.iloc[i]
        raw = reader.get_bytes(str(row["source_file"]), int(row["source_row"]))
        _, pid = canonical_prepare(raw, 256)
        stats.append(pid.numpy().reshape(3, -1))
    st = np.concatenate(stats, axis=1)
    noise_mean = st.mean(axis=1).astype(np.float32)
    noise_std = st.std(axis=1).astype(np.float32)

    results: Dict[str, Any] = {
        "subset": {"n": n, "real": 3000, "ai": 3000, "seed": 42,
                   "permutation_seed": 42, "noise_seed": 42},
        "pid_channel_mean": noise_mean.tolist(),
        "pid_channel_std": noise_std.tolist(),
    }

    # ---- paired model: all conditions on subset ----
    out, y, normal_scores = run_conditions(
        "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100", sub, perm, reader, device,
        ["normal", "zero_pid", "zero_ch0", "zero_ch1", "zero_ch2",
         "permuted_pid", "noise_pid"], noise_mean, noise_std)
    results["mns_pid_subset"] = out

    # ---- harness validation against Phase-1 stored subset scores ----
    stored = pd.read_parquet(OUT / "test_predictions" /
                             "rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100.parquet")
    st_scores = stored.set_index("sample_idx").loc[
        sub["sample_idx"].tolist(), "raw_score"].to_numpy(dtype=np.float64)
    max_diff = float(np.abs(st_scores - normal_scores).max())
    results["harness_validation"] = {
        "max_abs_score_diff_vs_phase1_stored": max_diff,
        "exact_within_1e-5": bool(max_diff < 1e-5),
    }

    # ---- best model: normal + zero-PiD on subset ----
    out2, _, _ = run_conditions(
        "rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100", sub, perm, reader, device,
        ["normal", "zero_pid"], noise_mean, noise_std)
    results["mnl_pid_subset"] = out2

    # ---- full-test zero-PiD, paired model ----
    model, cfg, thr = load_model("rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100", device)
    res = int(cfg.resolution)
    probs: List[np.ndarray] = []
    y_all: List[int] = []
    batch: List[torch.Tensor] = []
    for i in range(len(test)):
        row = test.iloc[i]
        raw = reader.get_bytes(str(row["source_file"]), int(row["source_row"]))
        rgb, pid = canonical_prepare(raw, res)
        batch.append(torch.cat([rgb, torch.zeros_like(pid)], dim=0))
        y_all.append(int(row["label_a"]))
        if len(batch) == 32 or i == len(test) - 1:
            probs.append(predict_probs(model, torch.stack(batch), device))
            batch = []
        if (i + 1) % 8000 == 0:
            print(f"  full-test zero-PiD: {i + 1}/{len(test)}", flush=True)
    s = np.concatenate(probs)
    y_full = np.asarray(y_all, dtype=np.int64)
    m = independent_metrics(y_full, s, thr)
    test_res = pd.read_csv(OUT / "test_results.csv").set_index("experiment_id")
    m["delta_vs_normal_roc_auc"] = m["roc_auc"] - float(
        test_res.loc["rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100", "roc_auc"])
    m["delta_vs_normal_f1"] = m["f1_score"] - float(
        test_res.loc["rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100", "f1_score"])
    results["mns_pid_full_test_zero_pid"] = m

    (PHASE2 / "pid_ablation_results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    for key in ("mns_pid_subset", "mnl_pid_subset"):
        for cond, mm in results[key]["conditions"].items():
            print(f"{key:16s} {cond:12s} ROC-AUC={mm['roc_auc']:.4f} "
                  f"bal={mm['balanced_accuracy']:.4f} f1={mm['f1_score']:.4f}")
    print("harness max score diff:", results["harness_validation"])
    print("full-test zero-PiD:", {k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in results["mns_pid_full_test_zero_pid"].items()})


if __name__ == "__main__":
    main()
