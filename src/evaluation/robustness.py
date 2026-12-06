"""Phase 5 — Block 4 Controlled Symmetric Compression Robustness Evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.ae.robustness import apply_jpeg_compression
from src.data.split_dataset import SplitImageDataset
from src.experiments.config import ExperimentConfig
from src.forensics.pipeline import ForensicPipeline
from src.rgb.branch_a_lab import extract_branch_a_lab_maps
from src.rgb.branch_b_nqp import compute_pid_residual
from src.training.forensic_features import (
    CANONICAL_FORENSIC_BRANCHES,
    resolve_forensic_feature_names,
)
from src.training.models import LightGBMClassifierWrapper

from .metrics import compute_binary_metrics

COMPRESSION_GRID: Tuple[Tuple[str, Optional[int]], ...] = (
    ("Clean", None),
    ("Q95", 95),
    ("Q80", 80),
    ("Q60", 60),
    ("Q40", 40),
    ("Q20", 20),
)


def evaluate_compression_robustness(
    model: Any,
    config: ExperimentConfig,
    frozen_threshold: float,
    split: str = "validation",
    max_samples: Optional[int] = 500,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """Evaluate symmetric JPEG compression robustness across Clean, Q95, Q80, Q60, Q40, Q20."""
    img_ds = SplitImageDataset(
        split=split,
        resolution=config.resolution,
        return_metadata=True,
    )
    n_samples = len(img_ds) if max_samples is None else min(len(img_ds), int(max_samples))

    forensic_pipe = (
        ForensicPipeline(branches=CANONICAL_FORENSIC_BRANCHES)
        if config.pipeline == "forensic"
        else None
    )
    feat_names = (
        resolve_forensic_feature_names(config.feature_representation)
        if config.pipeline == "forensic"
        else None
    )
    rgb_mode = config.feature_representation.get("mode", "A")
    dev = device or (
        next(model.parameters()).device if isinstance(model, nn.Module) else torch.device("cpu")
    )

    results: List[Dict[str, Any]] = []
    for cond_name, quality in COMPRESSION_GRID:
        y_true: List[int] = []
        y_score: List[float] = []

        for idx in range(n_samples):
            rgb, label_a, meta = img_ds[idx]
            if quality is not None:
                rgb = apply_jpeg_compression(rgb, quality=quality)

            if config.pipeline == "forensic":
                assert forensic_pipe is not None and feat_names is not None
                fdict = forensic_pipe.extract(rgb)
                x_vec = np.asarray([[float(fdict[n]) for n in feat_names]], dtype=np.float32)
                if isinstance(model, LightGBMClassifierWrapper):
                    score = float(model.predict_proba(x_vec)[0])
                else:
                    assert isinstance(model, nn.Module)
                    model.eval()
                    with torch.no_grad():
                        logit = model(torch.from_numpy(x_vec).to(dev))
                        score = float(torch.sigmoid(logit).item())
            else:
                tensors = [rgb]
                if rgb_mode in ("B", "D"):
                    tensors.append(extract_branch_a_lab_maps(rgb))
                if rgb_mode in ("C", "D"):
                    tensors.append(compute_pid_residual(rgb, s=0.2, sample_id=meta["image_id"]))
                inp = torch.cat(tensors, dim=0).unsqueeze(0).to(dev)
                assert isinstance(model, nn.Module)
                model.eval()
                with torch.no_grad():
                    logit = model(inp)
                    score = float(torch.sigmoid(logit).item())

            y_true.append(int(label_a))
            y_score.append(score)

        metrics = compute_binary_metrics(
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_score, dtype=np.float64),
            threshold=frozen_threshold,
        )
        results.append({
            "condition": cond_name,
            "jpeg_quality": quality,
            "split": split,
            **metrics,
        })

    return results
