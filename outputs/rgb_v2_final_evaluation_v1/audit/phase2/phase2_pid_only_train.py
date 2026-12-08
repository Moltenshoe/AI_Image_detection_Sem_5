"""Phase 2.4 C — PiD-only diagnostic classifier (read-only w.r.t. existing artifacts).

Question: do the 3 PiD channels alone carry strong classification signal?

Diagnostic-only model: MobileNetV3-Small (same family as the paired experiment),
input = PiD map only (3 channels, raw residual values), resolution 256.
Training subset: 6,000 train rows (3,000 Real + 600 per generator), seed 42.
Held-out train slice (1,200 rows, seed 43) for the decision threshold (Youden) — NO test
labels are used for thresholding. Evaluation on the 6,000-row test subset
(identical selection to the PiD ablations, seed 42).

This does NOT retrain or modify any of the 11 original experiments.
Writes only under audit/phase2/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_common import (  # noqa: E402
    PHASE2, ShardReader, canonical_prepare, load_split_rows, independent_metrics,
)
from src.training.models import MobileNetV3Classifier  # noqa: E402
from src.training.resource_safety import MemoryGuard, ResourceSafetyPolicy  # noqa: E402


def sample_rows(rows: pd.DataFrame, n_real: int, n_per_gen: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    parts = []
    real = rows[rows["label_a"] == 0]
    parts.append(real.iloc[np.sort(rng.choice(len(real), n_real, replace=False))])
    for gen in ["SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"]:
        pool = rows[rows["generator_name"] == gen]
        parts.append(pool.iloc[np.sort(rng.choice(len(pool), n_per_gen, replace=False))])
    return pd.concat(parts).sort_values("sample_idx").reset_index(drop=True)


def collect(reader: ShardReader, df: pd.DataFrame, tag: str):
    xs, ys = [], []
    for i, (_, row) in enumerate(df.iterrows()):
        raw = reader.get_bytes(str(row["source_file"]), int(row["source_row"]))
        _, pid = canonical_prepare(raw, 256)
        xs.append(pid.half())
        ys.append(int(row["label_a"]))
        if (i + 1) % 2000 == 0:
            print(f"  [{tag}] {i + 1}/{len(df)}", flush=True)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.float32)


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = ShardReader()
    guard = MemoryGuard(ResourceSafetyPolicy())

    train = load_split_rows("train")
    test = load_split_rows("test")
    sub_train = sample_rows(train, 3000, 600, seed=42).reset_index(drop=True)
    sub_test = sample_rows(test, 3000, 600, seed=42).reset_index(drop=True)  # == ablation subset

    # threshold-selection slice: 1,200 rows carved from train (seed 43), no test labels
    thr_rows = sample_rows(train, 600, 120, seed=43).reset_index(drop=True)

    print("collecting PiD tensors (train)...", flush=True)
    Xtr, ytr = collect(reader, sub_train, "train")
    print("collecting PiD tensors (thr)...", flush=True)
    Xth, yth = collect(reader, thr_rows, "thr")
    print("collecting PiD tensors (test)...", flush=True)
    Xte, yte = collect(reader, sub_test, "test")

    model = MobileNetV3Classifier(in_channels=3, variant="small",
                                  pretrained=False, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    t0 = time.time()
    n = len(Xtr)
    for epoch in range(2):
        perm = np.random.RandomState(42 + epoch).permutation(n)
        model.train()
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            xb = Xtr[idx].to(device).float()
            yb = ytr[idx].to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        snap = guard.snapshot(device=device)
        print(f"epoch {epoch}: loss={float(loss):.4f} "
              f"avail_ram={snap['sys_available_ram_mb']/1024:.2f}GB "
              f"vram={snap.get('cuda_used_vram_mb', 0)/1024:.2f}GB", flush=True)

    model.eval()

    @torch.inference_mode()
    def probs(X):
        out = []
        for i in range(0, len(X), 64):
            out.append(torch.sigmoid(model(X[i:i + 64].to(device).float())).squeeze(-1).cpu().numpy())
        return np.concatenate(out)

    p_th = probs(Xth)
    p_te = probs(Xte)

    # Youden threshold from TRAIN-side held-out slice only
    best = (0.0, 0.5)
    ys = yth.numpy()
    cand = np.unique(np.round(p_th, 4))
    best = (0.0, 0.5)
    for t in cand:
        pred = (p_th >= t).astype(int)
        tp_ = ((pred == 1) & (ys == 1)).sum()
        fn_ = ((pred == 0) & (ys == 1)).sum()
        tn_ = ((pred == 0) & (ys == 0)).sum()
        fp_ = ((pred == 1) & (ys == 0)).sum()
        j = tp_ / max(tp_ + fn_, 1) + tn_ / max(tn_ + fp_, 1) - 1.0
        if j > best[0]:
            best = (float(j), float(t))
    thr_used = best[1]

    results = {
        "model": "MobileNetV3-Small (3ch, PiD input only), diagnostic-only, 2 epochs, AdamW lr=1e-3, batch 32",
        "train_subset": {"n": len(sub_train), "real": 3000, "ai": 3000, "seed": 42},
        "threshold_slice": {"n": len(thr_rows), "seed": 43,
                            "youden_threshold": thr_used,
                            "note": "threshold chosen on train-side slice only; no test labels used"},
        "test_subset": {"n": len(sub_test), "real": 3000, "ai": 3000, "seed": 42,
                        "note": "identical selection to the PiD ablation subset"},
        "training_seconds": round(time.time() - t0, 1),
        "metrics_at_youden_threshold": independent_metrics(yte.numpy(), p_te, thr_used),
        "metrics_at_0.5": independent_metrics(yte.numpy(), p_te, 0.5),
    }
    (PHASE2 / "pid_only_results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
