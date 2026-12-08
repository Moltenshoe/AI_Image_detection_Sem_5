"""Train-only PCA dimensionality reduction for forensic feature matrices (Phase 2).

Contract (DEC-scope: representation study only, no protocol changes):

1. The scaler is fit on TRAINING data only.
2. PCA is fit on TRAINING data only (never on validation/test).
3. Validation/test data are transformed with the exact fitted train objects.
4. Source columns are aligned by FEATURE NAME (the ordered `feature_names` list
   is part of the fit identity — the Phase 1 ordering bug must not recur).
5. Fit artifacts persist the scaler + PCA objects plus full metadata
   (original feature count, retained component count, explained variance
   ratio, cumulative explained variance, transformation configuration).
6. Fitting is deterministic (`svd_solver="full"`; no randomized SVD).
7. Transformed matrices may be cached per (fit key, split) and are only reused
   after exact sample-ID/label alignment validation.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.materializer import PREPROCESSING_VERSION

PCA_SCHEMA_VERSION = 1
PCA_CACHE_SUBDIR = "pca"


@dataclass
class PCAFitSpec:
    """Identity of one PCA fit. Any change yields a different cache key."""

    feature_names: List[str]  # ordered source columns
    n_components: int
    scaler: str = "standard"
    seed: int = 42
    train_fraction: float = 1.0
    resolution: int = 256
    dataset_version: str = "defactify_v1"
    preprocessing_version: str = PREPROCESSING_VERSION

    def __post_init__(self) -> None:
        self.feature_names = [str(n) for n in self.feature_names]
        if not self.feature_names:
            raise ValueError("PCAFitSpec.feature_names must be non-empty.")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("PCAFitSpec.feature_names must be unique (name-aligned columns).")
        if int(self.n_components) != self.n_components or self.n_components < 1:
            raise ValueError(f"n_components must be a positive integer, got {self.n_components}.")
        if self.n_components > len(self.feature_names):
            raise ValueError(
                f"n_components={self.n_components} exceeds source dimensionality "
                f"{len(self.feature_names)}."
            )
        if self.scaler != "standard":
            raise ValueError(f"Unsupported scaler '{self.scaler}' (only 'standard').")

    def cache_key(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PCATransformer:
    """A fitted, persisted train-only scaler+PCA transformation."""

    spec: PCAFitSpec
    scaler: Any
    pca: Any
    explained_variance_ratio_: np.ndarray = field(default_factory=lambda: np.empty(0))
    cumulative_explained_variance_: np.ndarray = field(default_factory=lambda: np.empty(0))
    fit_num_samples: int = 0

    @property
    def component_names(self) -> List[str]:
        return [f"pca_{i:03d}" for i in range(int(self.spec.n_components))]

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"PCA transform expects 2D matrix, got shape {X.shape}.")
        if X.shape[1] != len(self.spec.feature_names):
            raise ValueError(
                f"PCA source-column mismatch: got {X.shape[1]} columns, fit expects "
                f"{len(self.spec.feature_names)} (ordered by feature name). "
                "Reorder the input columns by the fit's feature_names before transforming."
            )
        Z = self.pca.transform(self.scaler.transform(X))
        return np.ascontiguousarray(Z, dtype=np.float32)

    def metadata(self) -> Dict[str, Any]:
        return {
            "schema_version": PCA_SCHEMA_VERSION,
            "spec": self.spec.to_dict(),
            "cache_key": self.spec.cache_key(),
            "original_feature_count": len(self.spec.feature_names),
            "retained_component_count": int(self.spec.n_components),
            "component_names": self.component_names,
            "explained_variance_ratio": [float(v) for v in self.explained_variance_ratio_],
            "cumulative_explained_variance": [float(v) for v in self.cumulative_explained_variance_],
            "total_explained_variance": float(np.sum(self.explained_variance_ratio_)),
            "transformation": {
                "scaler": self.spec.scaler,
                "scaler_mean": [float(v) for v in np.asarray(self.scaler.mean_, dtype=np.float64)],
                "scaler_scale": [float(v) for v in np.asarray(self.scaler.scale_, dtype=np.float64)],
                "pca_solver": "full",
                "pca_whiten": False,
                "pca_components_shape": [int(v) for v in self.pca.components_.shape],
                "seed": int(self.spec.seed),
            },
            "fit": {
                "fit_split": "train",
                "fit_num_samples": int(self.fit_num_samples),
                "train_fraction": float(self.spec.train_fraction),
                "deterministic": True,
            },
        }

    # ---- persistence -------------------------------------------------
    def save(self, cache_dir: str) -> Tuple[str, str]:
        os.makedirs(cache_dir, exist_ok=True)
        key = self.spec.cache_key()
        pkl_path = os.path.join(cache_dir, f"fit_{key}.pkl")
        json_path = os.path.join(cache_dir, f"fit_{key}.json")
        tmp_pkl = f"{pkl_path}.tmp.pkl"
        with open(tmp_pkl, "wb") as f:
            pickle.dump({"scaler": self.scaler, "pca": self.pca, "spec": self.spec.to_dict()}, f)
        os.replace(tmp_pkl, pkl_path)
        tmp_json = f"{json_path}.tmp.json"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(self.metadata(), f, indent=2)
        os.replace(tmp_json, json_path)
        return pkl_path, json_path

    @classmethod
    def load(cls, cache_dir: str, spec: PCAFitSpec) -> "PCATransformer":
        key = spec.cache_key()
        pkl_path = os.path.join(cache_dir, f"fit_{key}.pkl")
        json_path = os.path.join(cache_dir, f"fit_{key}.json")
        if not (os.path.isfile(pkl_path) and os.path.isfile(json_path)):
            raise FileNotFoundError(f"PCA fit artifacts not found for key {key} in {cache_dir}.")
        with open(pkl_path, "rb") as f:
            blob = pickle.load(f)
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("spec") != spec.to_dict():
            raise ValueError("PCA fit metadata does not match the requested spec.")
        tr = cls(spec=spec, scaler=blob["scaler"], pca=blob["pca"])
        tr.explained_variance_ratio_ = np.asarray(meta["explained_variance_ratio"], dtype=np.float64)
        tr.cumulative_explained_variance_ = np.asarray(
            meta["cumulative_explained_variance"], dtype=np.float64
        )
        tr.fit_num_samples = int(meta.get("fit", {}).get("fit_num_samples", 0))
        return tr


def fit_pca_transformer(
    X_train: np.ndarray,
    spec: PCAFitSpec,
    y_train: Optional[np.ndarray] = None,
) -> PCATransformer:
    """Fit scaler+PCA on TRAINING data only. Deterministic (full SVD)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from src.data.pixel_input_contract import assert_pixel_only_feature_names

    assert_pixel_only_feature_names(spec.feature_names, context="PCA input features")

    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X_train must be 2D, got {X.shape}.")
    if X.shape[1] != len(spec.feature_names):
        raise ValueError(
            f"X_train has {X.shape[1]} columns but spec declares "
            f"{len(spec.feature_names)} feature names."
        )
    if not np.all(np.isfinite(X)):
        raise ValueError("X_train contains non-finite values; cannot fit PCA.")
    max_k = min(X.shape[0], X.shape[1])
    if spec.n_components > max_k:
        raise ValueError(
            f"n_components={spec.n_components} exceeds min(n_samples, n_features)={max_k}."
        )

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)  # fit on TRAIN only
    pca = PCA(n_components=int(spec.n_components), svd_solver="full", whiten=False,
              random_state=int(spec.seed))
    pca.fit(Xs)  # fit on TRAIN only

    evr = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    return PCATransformer(
        spec=spec,
        scaler=scaler,
        pca=pca,
        explained_variance_ratio_=evr,
        cumulative_explained_variance_=np.cumsum(evr),
        fit_num_samples=int(X.shape[0]),
    )


def load_or_fit_pca(
    X_train: np.ndarray,
    spec: PCAFitSpec,
    cache_dir: Optional[str],
    y_train: Optional[np.ndarray] = None,
) -> Tuple[PCATransformer, bool]:
    """Return (transformer, from_cache). Fits only when no valid cached fit exists."""
    if cache_dir is not None:
        key = spec.cache_key()
        pkl_path = os.path.join(cache_dir, f"fit_{key}.pkl")
        json_path = os.path.join(cache_dir, f"fit_{key}.json")
        if os.path.isfile(pkl_path) and os.path.isfile(json_path):
            try:
                return PCATransformer.load(cache_dir, spec), True
            except (ValueError, KeyError, OSError, pickle.UnpicklingError):
                pass  # fall through to refit
    transformer = fit_pca_transformer(X_train, spec, y_train=y_train)
    if cache_dir is not None:
        transformer.save(cache_dir)
    return transformer, False


# ---- transformed-matrix cache (safe reuse across models) -------------------

def _transformed_cache_path(cache_dir: str, key: str, split: str) -> str:
    return os.path.join(cache_dir, f"transformed_{split}_{key}.npz")


def save_transformed_split(
    cache_dir: Optional[str],
    spec: PCAFitSpec,
    split: str,
    X: np.ndarray,
    y: np.ndarray,
    sample_idx: Sequence[int],
) -> Optional[str]:
    """Persist one transformed split matrix (reused by every model with the same fit)."""
    if cache_dir is None:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    path = _transformed_cache_path(cache_dir, spec.cache_key(), split)
    tmp = f"{path}.tmp.npz"
    np.savez_compressed(
        tmp,
        X=np.ascontiguousarray(X, dtype=np.float32),
        y=np.asarray(y, dtype=np.int64),
        sample_idx=np.asarray(sample_idx, dtype=np.int64),
    )
    os.replace(tmp, path)
    return path


def load_transformed_split(
    cache_dir: Optional[str],
    spec: PCAFitSpec,
    split: str,
    expected_sample_idx: Sequence[int],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load a transformed split ONLY if sample IDs match exactly (order-preserving)."""
    if cache_dir is None:
        return None
    path = _transformed_cache_path(cache_dir, spec.cache_key(), split)
    if not os.path.isfile(path):
        return None
    try:
        loaded = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None
    expected = np.asarray(expected_sample_idx, dtype=np.int64)
    if loaded["sample_idx"].shape != expected.shape or not np.array_equal(
        loaded["sample_idx"], expected
    ):
        return None  # alignment cannot be proven — never reuse
    return loaded["X"].astype(np.float32), loaded["y"].astype(np.int64)