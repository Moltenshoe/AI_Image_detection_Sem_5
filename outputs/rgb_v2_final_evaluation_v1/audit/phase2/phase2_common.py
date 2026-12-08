"""Shared read-only utilities for Phase 2 model diagnostics.

Reproduces the EXACT canonical RGB v2 sample pipeline using the project's own
functions (preprocess -> resize_canonical_uint8 -> /255 -> compute_pid_residual),
with optional diagnostic transforms applied to the ORIGINAL decoded image before
canonical preprocessing. PiD is recomputed after any transform (never stale).

Nothing here modifies project code, checkpoints, manifests or results.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import centered_square_crop, resize_to_canonical  # noqa: E402
from src.data.split_dataset import resize_canonical_uint8  # noqa: E402
from src.rgb.branch_b_nqp.pid import compute_pid_residual  # noqa: E402
from src.experiments.config import ExperimentConfig, validate_checkpoint_compatibility  # noqa: E402
from src.training.models import build_model  # noqa: E402

MAN = PROJECT_ROOT / "outputs" / "data_integrity" / "deduplicated_split_v1"
RAW_DIR = PROJECT_ROOT / "data" / "defactify" / "data"
EXP_ROOT = PROJECT_ROOT / "outputs" / "experiments"
OUT = PROJECT_ROOT / "outputs" / "rgb_v2_final_evaluation_v1"
PHASE2 = OUT / "audit" / "phase2"


def load_split_rows(split: str) -> pd.DataFrame:
    df = pd.read_parquet(MAN / f"{split}_retained.parquet")
    return df.reset_index(drop=True)


class ShardReader:
    """Cached row-group reader for raw dataset shards (read-only)."""

    def __init__(self) -> None:
        self._pf: Dict[str, pq.ParquetFile] = {}
        self._offsets: Dict[str, np.ndarray] = {}
        self._cache: Dict[Tuple[str, int], Any] = {}

    def _init(self, sf: str) -> None:
        if sf not in self._pf:
            pf = pq.ParquetFile(RAW_DIR / sf)
            offs = np.cumsum([0] + [pf.metadata.row_group(i).num_rows
                                    for i in range(pf.metadata.num_row_groups)])
            self._pf[sf] = pf
            self._offsets[sf] = offs

    def get_bytes(self, sf: str, row: int) -> bytes:
        self._init(sf)
        offs = self._offsets[sf]
        rg = int(np.searchsorted(offs, row, side="right") - 1)
        key = (sf, rg)
        if key not in self._cache:
            col = self._pf[sf].read_row_group(rg, columns=["Image"]).column("Image").to_pylist()
            self._cache = {k: v for k, v in self._cache.items() if k[0] == sf}  # keep one shard
            self._cache[key] = col
        col = self._cache[key]
        return col[row - int(offs[rg])]["bytes"]


def canonical_prepare(
    raw_bytes: bytes,
    resolution: int = 256,
    transform: Optional[Any] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (rgb_tensor[3,H,W] in [0,1], pid_tensor[3,H,W]) exactly as training does.

    *transform* (if given) receives the ORIGINAL decoded PIL RGB image and must
    return a PIL image; it is applied before canonical Block 1 preprocessing.
    PiD is computed AFTER preprocessing at the experiment resolution.
    """
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if transform is not None:
        img = transform(img)
    img = centered_square_crop(img)
    img = resize_to_canonical(img)                     # -> 256x256 cv2.INTER_AREA
    arr = np.array(img, dtype=np.uint8, copy=True)
    if resolution != 256:
        arr = resize_canonical_uint8(arr, resolution)
    rgb = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    pid = compute_pid_residual(rgb, s=0.2, sample_id=None)
    return rgb, pid


def load_model(experiment_id: str, device: torch.device) -> Tuple[torch.nn.Module, ExperimentConfig, float]:
    d = EXP_ROOT / experiment_id
    cfg = ExperimentConfig.load(str(d / "config.json"))
    model = build_model(cfg)
    ckpt = torch.load(d / "checkpoints" / "best_checkpoint.pt",
                      map_location="cpu", weights_only=False)
    validate_checkpoint_compatibility(ckpt, cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    vres = json.loads((d / "validation_results.json").read_text(encoding="utf-8"))
    t = vres.get("frozen_threshold", vres.get("threshold"))
    if isinstance(t, dict):
        t = t.get("value", t.get("threshold"))
    thr = float(t)
    return model, cfg, thr


@torch.inference_mode()
def predict_probs(model: Any, batch: torch.Tensor, device: torch.device) -> np.ndarray:
    out = []
    for i in range(0, len(batch), 64):
        x = batch[i:i + 64].to(device)
        logits = model(x)
        out.append(torch.sigmoid(logits).squeeze(-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float64)


def independent_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    pred = (s >= float(thr)).astype(np.int64)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {
        "num_samples": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float((tpr + tnr) / 2.0),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tpr),
        "specificity": float(tnr),
        "f1_score": float(2 * (tp / max(tp + fp, 1)) * tpr
                        / max((tp / max(tp + fp, 1)) + tpr, 1e-12)),
        "roc_auc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "mean_score_real": float(s[y == 0].mean()),
        "mean_score_ai": float(s[y == 1].mean()),
    }
