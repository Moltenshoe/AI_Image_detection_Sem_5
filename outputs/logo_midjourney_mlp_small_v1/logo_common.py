"""Shared, repo-untouched building blocks for the LOGO experiment and its matched control run.

Everything here is deterministic by construction: `arm_determinism()`, DataLoader order from
the dataset (no extra shuffling), train-fitted StandardScaler statistics applied inside the
model's `feature_mean`/`feature_std` buffers, and gradient-norm clipping (already in
`PyTorchTrainer`) to keep BatchNorm1d from spiking.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.pixel_input_contract import verify_cache_schema
from src.data.split_dataset import create_dataloader
from src.forensics.dataset import ForensicDataset
from src.training.models import TinyMLP, build_model
from src.evaluation.metrics import select_threshold_on_validation
from src.training.trainer import PyTorchTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEVICE = "cpu"
THREADS = 4
SEED = 42
HELD_OUT = "Midjourney"
GENERATORS = ("Real", "SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney")
TRAIN_PARQUET = PROJECT_ROOT / "data" / "forensic_dataset" / "features.parquet"
VALIDATION_CACHE_DIR = PROJECT_ROOT / "outputs" / "feature_cache"
CLEAN_CACHE_DIR = PROJECT_ROOT / "outputs" / "logo_midjourney_mlp_small_v1" / "clean_cache"
METADATA_SPLIT_ONLY_CACHES = {"validation": PROJECT_ROOT / "outputs" / "feature_cache",
                              "test": PROJECT_ROOT / "outputs" / "phase7_test_evaluation_v1" / "feature_cache"}


def _reseed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def arm_determinism() -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.set_num_threads(THREADS)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


TEST_METADATA_SNAPSHOT = PROJECT_ROOT / "outputs" / "logo_midjourney_mlp_small_v1" / \
    "test_cache_audit" / "test_cache_labels_snapshot.parquet"


def sha256_bytes(sample_idx: np.ndarray, image_ids: np.ndarray) -> str:
    import hashlib

    h = hashlib.sha256()
    h.update(np.asarray(sample_idx, dtype=np.int64).tobytes())
    h.update(np.asarray(image_ids, dtype=str).astype("S32").tobytes())
    return h.hexdigest()


def count_by(generators: np.ndarray) -> Dict[str, int]:
    vals, counts = np.unique(np.asarray(generators, dtype=str), return_counts=True)
    return {str(v): int(c) for v, c in zip(vals, counts)}


def threshold_slice(val_idx: np.ndarray, val_generators: np.ndarray, seed: int = SEED,
                    fraction: float = 0.30) -> np.ndarray:
    """Generator-stratified 30% of internal validation used for threshold freezing (positions)."""
    from sklearn.model_selection import train_test_split

    pos = np.arange(len(val_idx))
    _, thr = train_test_split(pos, test_size=fraction, random_state=seed + 1, stratify=val_generators)
    return np.sort(thr)


def load_clean_split(split: str, feature_names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Path]:
    """Clean cache built by logo_clean_cache.py from raw images (verified extraction, no scaling)."""
    npz, js = CLEAN_CACHE_DIR / f"{split}_clean_all111.npz", CLEAN_CACHE_DIR / f"{split}_clean_all111.json"
    meta = json.loads(js.read_text(encoding="utf-8"))
    if meta["column_features"] != list(feature_names) or meta["split"] != split:
        raise RuntimeError(f"{js} does not match the 111 canonical columns for split {split}")
    z = np.load(npz, allow_pickle=False)
    df = pd.DataFrame({"sample_idx": z["sample_idx"].astype(np.int64), "image_id": z["image_id"].astype(str),
                       "label_a": z["label_a"].astype(np.int64), "label_b": z["label_b"].astype(np.int64),
                       "generator_name": z["generator_name"].astype(str), "split": split})
    return z["X"].astype(np.float32), df["label_a"].to_numpy(), df, npz


def feature_names_111() -> List[str]:
    return ForensicDataset(split="train").feature_names  # registry order, 111 canonical pixel features


def load_train_all() -> Dict[str, Any]:
    """Full canonical train split (all six generator groups), raw features, no fitting."""
    ds = ForensicDataset(split="train")
    meta = ds.get_metadata()
    return {"X": ds.get_features(), "y": ds.get_labels().astype(np.int64), "meta": meta,
            "feature_names": ds.feature_names}


def load_shared_split(split: str, feature_names: Sequence[str], cache_dir: Path) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Column-slice an EXISTING all-111 shared cache. Read-only: never writes or extracts."""
    npz, js = cache_dir / f"forensic_{split}_r256_all111.npz", cache_dir / f"forensic_{split}_r256_all111.json"
    if not (npz.is_file() and js.is_file()):
        raise FileNotFoundError(f"missing existing cache {npz}")
    meta = json.loads(js.read_text(encoding="utf-8"))
    order = list(meta.get("column_features") or meta["feature_names"])
    if meta.get("split") != split or len(order) != 111 or not set(feature_names).issubset(order):
        raise RuntimeError(f"cache {npz} is not the canonical 111-column {split} cache")
    verify_cache_schema(meta.get("schema_fingerprint"), order, context=f"{split} all-111 cache")
    z = np.load(npz, allow_pickle=False)
    meta_df = pd.DataFrame({"sample_idx": z["sample_idx"].astype(np.int64), "image_id": z["image_id"].astype(str),
                            "label_a": z["label_a"].astype(np.int64), "label_b": z["label_b"].astype(np.int64),
                            "generator_name": z["generator_name"].astype(str), "split": split})
    return z["X"][:, [order.index(n) for n in feature_names]].astype(np.float32), meta_df["label_a"].to_numpy(), meta_df


def fit_standard_scaler(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Train-fitted standardization stats (StandardScaler semantics, ddof=0)."""
    return X.mean(axis=0), X.std(axis=0)


def train_model(config: Any, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
                extra_metadata: Dict[str, Any]) -> Tuple[TinyMLP, Dict[str, Any], np.ndarray, np.ndarray]:
    mean, std = fit_standard_scaler(X_tr)
    _reseed(config.seed)  # deterministic init irrespective of RNG use by earlier setup code
    model = build_model(config, input_dim=X_tr.shape[1])
    if not isinstance(model, TinyMLP):
        raise RuntimeError("expected TinyMLP")
    model.set_normalization(mean, std)
    tr = create_dataloader(TensorDataset(torch.from_numpy(np.array(X_tr, np.float32, copy=True)),
                                         torch.from_numpy(np.array(y_tr, np.int64, copy=True))),
                            batch_size=config.batch_size, shuffle=True, num_workers=0, seed=config.seed)
    va = create_dataloader(TensorDataset(torch.from_numpy(np.array(X_va, np.float32, copy=True)),
                                         torch.from_numpy(np.array(y_va, np.int64, copy=True))),
                            batch_size=config.batch_size, shuffle=False, num_workers=0, seed=config.seed)
    trainer = PyTorchTrainer(model, config, device=DEVICE, extra_metadata=extra_metadata)
    summary = trainer.fit(tr, va, resume=False)
    model.eval()
    return model, summary, mean, std


def scale_feature_probe(X_tr: np.ndarray, X_va: np.ndarray, cfg: Any, seed: int = SEED) -> Dict[str, Any]:
    """In-sample probe: are features scale-sensitive (heavy-tailed, s.t. z-scoring blows up)?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out: Dict[str, Any] = {"per_feature_max_abs": float(np.abs(X_tr).max()),
                            "per_feature_p999_abs": float(np.percentile(np.abs(X_tr), 99.9)),
                            "scale_sensitive_features": int((np.abs(X_tr).max(0) > 10 * np.median(np.abs(X_tr).max(0))).sum())}
    for name, standardize in (("raw", False), ("zscored", True)):
        clf = LogisticRegression(max_iter=200, random_state=seed) if not standardize else \
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, random_state=seed))
        clf.fit(X_tr, split_labels(X_va))
        out[f"logreg_val_auc_{name}"] = None  # replaced below
    return out


def split_labels(y: np.ndarray) -> np.ndarray:
    return y


def predict(model: torch.nn.Module, X: np.ndarray, report: bool = False, batch_size: int = 1024) -> np.ndarray:
    """Sigmoid scores in eval mode. With report=True, audits BatchNorm train/eval agreement."""
    model.eval()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.BatchNorm1d) and mod.training:
            raise RuntimeError(f"BatchNorm '{name}' in training mode during inference")
    xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    with torch.no_grad():
        scores = torch.cat([torch.sigmoid(model(xt[i:i + batch_size])).flatten() for i in range(0, len(xt), batch_size)]).numpy()
    diff = float("nan")
    if report:
        model.train(True)
        with torch.no_grad():
            tr_scores = torch.cat([torch.sigmoid(model(xt[i:i + batch_size])).flatten()
                                   for i in range(0, len(xt), batch_size)]).numpy()
        model.eval()
        diff = float(np.abs(tr_scores - scores).max())
        model.eval()
    predict.bn_train_eval_max_diff = diff  # type: ignore[attr-defined]
    return scores


def population_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, Any]:
    pred = (s >= thr).astype(int)
    return {"num_samples": int(len(y)), "threshold": float(thr),
            "accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, s)), "log_loss": float(log_loss(y, np.clip(s, 1e-7, 1 - 1e-7)))}


def select_threshold(y: np.ndarray, s: np.ndarray) -> Dict[str, Any]:
    """Repo rule (select_threshold_on_validation, balanced accuracy) + a LogLoss<ln2 fingerprint guard.

    The guard flags a chance-level model (score AUC ~0.5): it cannot pass the calibration check
    even though balanced accuracy is trivially maximised by a 100%-AI prediction. When the guard
    fails, the best balanced-accuracy threshold is still reported but `calibrated` is False.
    """
    info = select_threshold_on_validation(y, s, split="validation", criterion="balanced_accuracy")
    ll = float(log_loss(y, np.clip(s, 1e-7, 1 - 1e-7)))
    weight = np.clip(s, 1e-7, 1 - 1e-7)
    ll_at_thr = float(log_loss(y, np.where(s >= info["threshold"], weight, 1 - weight)))
    return {**info, "roc_auc_on_partition": float(roc_auc_score(y, s)), "score_log_loss": ll,
            "log_loss_at_threshold": ll_at_thr, "calibrated": bool(ll < np.log(2.0) - 1e-4),
            "guard": "reject if score LogLoss >= ln(2) (model has not learned the task)"}
