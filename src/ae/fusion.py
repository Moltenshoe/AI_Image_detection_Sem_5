"""Block 3/4 — Lightweight Fusion Classifier & Disjoint 3-Way Validation Splitter.

Combines reconstruction-derived features from Branch A (Pixel) and Branch B (Feature):
    all_6        : [log(E_pr+eps), log(E_pa+eps), S_pixel, log(E_fr+eps), log(E_fa+eps), S_feature]
    log_errors_4 : [log(E_pr+eps), log(E_pa+eps), log(E_fr+eps), log(E_fa+eps)]
    scores_2     : [S_pixel, S_feature]

Leakage Control:
    - Never fits on training-split reconstruction errors (in-sample bias).
    - Partitions validation into THREE strictly disjoint stratified sets:
        1. ae_val_idxs:    AE early-stopping & best-checkpoint selection ONLY.
        2. cal_idxs:       Fusion classifier & scaler fitting ONLY.
        3. threshold_idxs: Untouched partition for final threshold selection ONLY.
    - Test data never enters AE selection, fusion fitting, or threshold selection.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, Literal, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

FUSION_FEATURE_COLUMNS: Tuple[str, ...] = (
    "error_pixel_real",
    "error_pixel_ai",
    "score_pixel",
    "error_feature_real",
    "error_feature_ai",
    "score_feature",
)

FusionFeatureSubset = Literal["all_6", "log_errors_4", "scores_2"]


def transform_fusion_features(
    df: pd.DataFrame,
    epsilon: float = 1e-8,
    feature_subset: FusionFeatureSubset = "all_6",
) -> np.ndarray:
    """Build numerically stable feature matrix in canonical column order."""
    missing = [c for c in FUSION_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required fusion feature columns: {missing}")
    # Pixel-only contract: fusion inputs are model-derived pixel scores only.
    from src.data.pixel_input_contract import assert_pixel_only_feature_names

    assert_pixel_only_feature_names(FUSION_FEATURE_COLUMNS, context="AE fusion feature matrix")

    e_pr = np.log(np.clip(df["error_pixel_real"].to_numpy(dtype=np.float64), 0.0, None) + epsilon)
    e_pa = np.log(np.clip(df["error_pixel_ai"].to_numpy(dtype=np.float64), 0.0, None) + epsilon)
    s_p = df["score_pixel"].to_numpy(dtype=np.float64)
    e_fr = np.log(np.clip(df["error_feature_real"].to_numpy(dtype=np.float64), 0.0, None) + epsilon)
    e_fa = np.log(np.clip(df["error_feature_ai"].to_numpy(dtype=np.float64), 0.0, None) + epsilon)
    s_f = df["score_feature"].to_numpy(dtype=np.float64)

    if feature_subset == "all_6":
        X = np.column_stack([e_pr, e_pa, s_p, e_fr, e_fa, s_f])
    elif feature_subset == "log_errors_4":
        X = np.column_stack([e_pr, e_pa, e_fr, e_fa])
    elif feature_subset == "scores_2":
        X = np.column_stack([s_p, s_f])
    else:
        raise ValueError(f"Unsupported feature_subset: {feature_subset!r}")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values encountered in fusion feature matrix.")
    return X


def split_validation_three_way(
    labels: Sequence[int],
    sample_idxs: Sequence[int],
    ae_val_fraction: float = 0.4,
    calibration_fraction: float = 0.3,
    seed: int = 42,
) -> Dict[str, Tuple[int, ...]]:
    """Deterministically partition validation into 3 disjoint stratified sample_idx sets."""
    if not (0.1 <= ae_val_fraction <= 0.8) or not (0.1 <= calibration_fraction <= 0.8):
        raise ValueError("Fractions must be in [0.1, 0.8].")
    if ae_val_fraction + calibration_fraction >= 0.95:
        raise ValueError("ae_val_fraction + calibration_fraction must leave >= 5% for threshold.")

    y = np.asarray(labels, dtype=int)
    s_idxs = np.asarray(sample_idxs, dtype=int)
    if len(y) != len(s_idxs) or len(y) == 0:
        raise ValueError("labels and sample_idxs must be non-empty and of equal length.")

    s1 = StratifiedShuffleSplit(n_splits=1, train_size=ae_val_fraction, random_state=seed)
    ae_pos, rem_pos = next(s1.split(np.zeros(len(y)), y))

    rem_y = y[rem_pos]
    cal_rel = calibration_fraction / (1.0 - ae_val_fraction)
    s2 = StratifiedShuffleSplit(n_splits=1, train_size=cal_rel, random_state=seed + 1)
    cal_rel_pos, thr_rel_pos = next(s2.split(np.zeros(len(rem_y)), rem_y))

    cal_pos = rem_pos[cal_rel_pos]
    thr_pos = rem_pos[thr_rel_pos]

    ae_set = tuple(int(s_idxs[i]) for i in ae_pos)
    cal_set = tuple(int(s_idxs[i]) for i in cal_pos)
    thr_set = tuple(int(s_idxs[i]) for i in thr_pos)

    if (
        set(ae_set).intersection(cal_set)
        or set(ae_set).intersection(thr_set)
        or set(cal_set).intersection(thr_set)
    ):
        raise RuntimeError("Validation 3-way partition is not disjoint.")

    return {
        "ae_val": ae_set,
        "fusion_cal": cal_set,
        "threshold_sel": thr_set,
    }


def split_validation_for_fusion(
    val_df: pd.DataFrame,
    calibration_fraction: float = 0.5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split a validation DataFrame into disjoint calibration and threshold sets."""
    if not (0.1 <= calibration_fraction <= 0.9):
        raise ValueError("calibration_fraction must be in [0.1, 0.9].")

    if "split" in val_df.columns:
        bad_splits = set(val_df["split"].astype(str)) - {"validation"}
        if bad_splits:
            raise ValueError(
                f"Fusion calibration must use validation split only, found: {bad_splits}"
            )

    y = val_df["label_a"].to_numpy(dtype=int)
    splitter = StratifiedShuffleSplit(
        n_splits=1, train_size=calibration_fraction, random_state=seed
    )
    cal_idx, thr_idx = next(splitter.split(np.zeros(len(val_df)), y))

    cal_df = val_df.iloc[cal_idx].reset_index(drop=True)
    thr_df = val_df.iloc[thr_idx].reset_index(drop=True)

    overlap = set(cal_df["sample_idx"]).intersection(set(thr_df["sample_idx"]))
    if overlap:
        raise RuntimeError(f"Calibration and threshold partitions overlap: {len(overlap)} rows.")

    return cal_df, thr_df


class FusionClassifier:
    """Lightweight fusion classifier (logistic regression or small MLP) over AE features."""

    def __init__(
        self,
        model_type: Literal["logistic", "mlp"] = "logistic",
        feature_subset: FusionFeatureSubset = "all_6",
        epsilon: float = 1e-8,
        seed: int = 42,
    ) -> None:
        if model_type not in ("logistic", "mlp"):
            raise ValueError(f"Unsupported fusion model_type: {model_type!r}")
        self.model_type = model_type
        self.feature_subset: FusionFeatureSubset = feature_subset
        self.epsilon = epsilon
        self.seed = seed
        self.scaler = StandardScaler()
        if model_type == "logistic":
            self.estimator = LogisticRegression(max_iter=1000, random_state=seed)
        else:
            self.estimator = MLPClassifier(
                hidden_layer_sizes=(16,),
                activation="relu",
                max_iter=500,
                random_state=seed,
            )
        self.is_fitted = False

    def fit(self, calibration_df: pd.DataFrame) -> "FusionClassifier":
        """Fit scaler and lightweight classifier on validation calibration partition only."""
        if "split" in calibration_df.columns:
            splits = set(calibration_df["split"].astype(str))
            if "test" in splits:
                raise ValueError("Test data must NEVER enter fusion classifier training.")

        X = transform_fusion_features(
            calibration_df, epsilon=self.epsilon, feature_subset=self.feature_subset
        )
        y = calibration_df["label_a"].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration data must contain both real (0) and AI (1) samples.")

        X_scaled = self.scaler.fit_transform(X)
        self.estimator.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return continuous P(AI | features) for label_a == 1."""
        if not self.is_fitted:
            raise RuntimeError("FusionClassifier must be fitted before calling predict_proba.")
        X = transform_fusion_features(
            df, epsilon=self.epsilon, feature_subset=self.feature_subset
        )
        X_scaled = self.scaler.transform(X)
        probs = self.estimator.predict_proba(X_scaled)[:, 1]
        if not np.isfinite(probs).all():
            raise ValueError("Non-finite probabilities produced by FusionClassifier.")
        return probs

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, path: str) -> "FusionClassifier":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FusionClassifier, loaded {type(obj)}")
        return obj
