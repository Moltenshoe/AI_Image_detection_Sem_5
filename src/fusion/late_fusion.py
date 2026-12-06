"""Late-Fusion Methods, Score Calibration, and 3-Way Validation Protocol.

Implements:
- Per-pipeline score calibration (Platt scaling / min-max / none) fitted on
  the dedicated `fusion_cal` partition only.
- Method 1: Equal-weight fusion (1/3, 1/3, 1/3).
- Method 2: Learned non-negative weighted fusion (w_f + w_r + w_a = 1).
- Method 3: Logistic regression stacking meta-classifier.
- Strict enforcement that test data never enters calibration, fusion fitting,
  or threshold selection.
"""

from __future__ import annotations

import json
import os
import pickle
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from src.ae.fusion import split_validation_three_way
from src.data.split_dataset import SplitImageDataset

PIPELINE_SCORE_COLS: Tuple[str, ...] = ("score_forensic", "score_rgb", "score_ae")
CalibrationMethod = Literal["platt", "minmax", "none"]
FusionMethodName = Literal["equal_weight", "learned_weighted", "logistic_stacking"]


def get_fusion_validation_partitions(seed: int = 42) -> Dict[str, Tuple[int, ...]]:
    """Return the canonical 3-way validation partition (3,600 / 2,700 / 2,700)
    aligned with Hybrid AE v2's `split_validation_three_way`.
    """
    val_ds = SplitImageDataset(split="validation", resolution=256)
    return split_validation_three_way(
        labels=val_ds.labels,
        sample_idxs=val_ds.sample_idxs,
        ae_val_fraction=0.4,
        calibration_fraction=0.3,
        seed=seed,
    )


def _assert_no_test_split(df: pd.DataFrame, stage: str) -> None:
    if "split" in df.columns:
        bad = set(df["split"].astype(str)) & {"test"}
        if bad:
            raise ValueError(f"Test split must NEVER be used during {stage}.")


class ScoreCalibrator:
    """Fits per-pipeline score calibration strictly on calibration data."""

    def __init__(self, method: CalibrationMethod = "platt") -> None:
        if method not in ("platt", "minmax", "none"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method: CalibrationMethod = method
        self.params: Dict[str, Dict[str, float]] = {}
        self._platt_models: Dict[str, LogisticRegression] = {}
        self.is_fitted: bool = False

    def fit(self, cal_df: pd.DataFrame) -> "ScoreCalibrator":
        _assert_no_test_split(cal_df, "score calibration")
        y = cal_df["label_a"].to_numpy(dtype=np.int64)
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration data must contain both real (0) and AI (1) samples.")

        self.params = {}
        self._platt_models = {}
        for col in PIPELINE_SCORE_COLS:
            s = cal_df[col].to_numpy(dtype=np.float64)
            if self.method == "platt":
                lr = LogisticRegression(max_iter=1000, random_state=42)
                lr.fit(s.reshape(-1, 1), y)
                self._platt_models[col] = lr
                self.params[col] = {
                    "coef": float(lr.coef_[0, 0]),
                    "intercept": float(lr.intercept_[0]),
                }
            elif self.method == "minmax":
                s_min = float(np.min(s))
                s_max = float(np.max(s))
                self.params[col] = {"min": s_min, "max": s_max}
            else:
                self.params[col] = {}

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("ScoreCalibrator must be fitted before transform().")
        cols: List[np.ndarray] = []
        for col in PIPELINE_SCORE_COLS:
            s = df[col].to_numpy(dtype=np.float64)
            if self.method == "platt":
                p = self._platt_models[col].predict_proba(s.reshape(-1, 1))[:, 1]
                cols.append(p)
            elif self.method == "minmax":
                s_min = self.params[col]["min"]
                s_max = self.params[col]["max"]
                denom = max(s_max - s_min, 1e-12)
                cols.append(np.clip((s - s_min) / denom, 0.0, 1.0))
            else:
                cols.append(s)
        return np.column_stack(cols)

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "params": self.params}


class EqualWeightFusion:
    """Method 1: Equal-weight late fusion (w = [1/3, 1/3, 1/3])."""

    def __init__(self) -> None:
        self.weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

    def fit(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "EqualWeightFusion":
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X @ self.weights, dtype=np.float64)

    def get_params(self) -> Dict[str, Any]:
        return {
            "method": "equal_weight",
            "weights": {
                "forensic": float(self.weights[0]),
                "rgb": float(self.weights[1]),
                "ae": float(self.weights[2]),
            },
        }


class LearnedWeightedFusion:
    """Method 2: Learned non-negative convex weights (w_f + w_r + w_a = 1)."""

    def __init__(self) -> None:
        self.weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        self.is_fitted = False

    def fit(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "LearnedWeightedFusion":
        y = np.asarray(y_cal, dtype=np.int64)
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration data must contain both classes.")
        X = np.clip(np.asarray(X_cal, dtype=np.float64), 1e-7, 1.0 - 1e-7)

        def _objective(w: np.ndarray) -> float:
            p = np.clip(X @ w, 1e-7, 1.0 - 1e-7)
            return float(log_loss(y, p))

        res = minimize(
            _objective,
            x0=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        w = np.clip(res.x, 0.0, 1.0)
        w_sum = float(np.sum(w))
        self.weights = w / w_sum if w_sum > 0 else np.array([1.0 / 3.0] * 3)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X @ self.weights, dtype=np.float64)

    def get_params(self) -> Dict[str, Any]:
        return {
            "method": "learned_weighted",
            "weights": {
                "forensic": float(self.weights[0]),
                "rgb": float(self.weights[1]),
                "ae": float(self.weights[2]),
            },
        }


class LogisticStackingFusion:
    """Method 3: Logistic regression stacking meta-classifier over the 3 scores."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.scaler = StandardScaler()
        self.estimator = LogisticRegression(max_iter=1000, random_state=self.seed)
        self.is_fitted = False

    def fit(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "LogisticStackingFusion":
        y = np.asarray(y_cal, dtype=np.int64)
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration data must contain both classes.")
        X_s = self.scaler.fit_transform(X_cal)
        self.estimator.fit(X_s, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LogisticStackingFusion must be fitted before predict_proba().")
        X_s = self.scaler.transform(X)
        return self.estimator.predict_proba(X_s)[:, 1].astype(np.float64)

    def get_params(self) -> Dict[str, Any]:
        return {
            "method": "logistic_stacking",
            "coefficients": {
                "forensic": float(self.estimator.coef_[0, 0]),
                "rgb": float(self.estimator.coef_[0, 1]),
                "ae": float(self.estimator.coef_[0, 2]),
            },
            "intercept": float(self.estimator.intercept_[0]),
        }


class UnifiedLateFusionEnsemble:
    """Self-contained, serializable 3-pipeline late-fusion ensemble."""

    def __init__(
        self,
        fusion_method: FusionMethodName = "learned_weighted",
        calibration_method: CalibrationMethod = "platt",
        seed: int = 42,
    ) -> None:
        self.fusion_method: FusionMethodName = fusion_method
        self.calibrator = ScoreCalibrator(method=calibration_method)
        if fusion_method == "equal_weight":
            self.combiner: Any = EqualWeightFusion()
        elif fusion_method == "learned_weighted":
            self.combiner = LearnedWeightedFusion()
        elif fusion_method == "logistic_stacking":
            self.combiner = LogisticStackingFusion(seed=seed)
        else:
            raise ValueError(f"Unsupported fusion_method: {fusion_method!r}")
        self.frozen_threshold: Optional[float] = None

    def fit(self, cal_df: pd.DataFrame) -> "UnifiedLateFusionEnsemble":
        _assert_no_test_split(cal_df, "late-fusion fitting")
        self.calibrator.fit(cal_df)
        X_cal = self.calibrator.transform(cal_df)
        y_cal = cal_df["label_a"].to_numpy(dtype=np.int64)
        self.combiner.fit(X_cal, y_cal)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.calibrator.transform(df)
        return self.combiner.predict_proba(X)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, path: str) -> "UnifiedLateFusionEnsemble":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected UnifiedLateFusionEnsemble, got {type(obj)}")
        return obj

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "fusion_method": self.fusion_method,
            "calibration": self.calibrator.to_dict(),
            "combiner_params": self.combiner.get_params(),
            "frozen_threshold": self.frozen_threshold,
        }
