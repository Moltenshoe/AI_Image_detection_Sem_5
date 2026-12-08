"""Phase 4 — Model Architectures & Factory for Forensic and RGB Pipelines.

Provides:
- Forensic models: LightGBMClassifierWrapper (small/large), TinyMLP (small/large)
- RGB models: MobileNetV3Classifier (small/large), ShuffleNetV2Classifier (small/large)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from src.experiments.config import ExperimentConfig
from src.rgb.input_contract import INPUT_CHANNELS, resolve_input_kind


class TinyMLP(nn.Module):
    """Compact MLP binary classifier for tabular forensic feature vectors."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = list(hidden_dims)
        self.dropout_p = float(dropout)

        # Registered standardization buffers (fitted on train split only)
        self.register_buffer("feature_mean", torch.zeros(self.input_dim, dtype=torch.float32))
        self.register_buffer("feature_std", torch.ones(self.input_dim, dtype=torch.float32))

        layers: List[nn.Module] = []
        in_d = self.input_dim
        for h_d in self.hidden_dims:
            layers.append(nn.Linear(in_d, int(h_d)))
            layers.append(nn.BatchNorm1d(int(h_d)))
            layers.append(nn.ReLU(inplace=True))
            if self.dropout_p > 0.0:
                layers.append(nn.Dropout(p=self.dropout_p))
            in_d = int(h_d)
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Set train-only feature standardization statistics."""
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        std_t = torch.where(std_t < 1e-6, torch.ones_like(std_t), std_t)
        self.feature_mean.copy_(mean_t)
        self.feature_std.copy_(std_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.feature_mean) / self.feature_std
        return self.net(x_norm)


def _adapt_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Expand a three-channel stem, retaining RGB weights and zeroing added inputs."""
    if conv.groups != 1:
        raise ValueError(f"RGB stem adaptation requires groups=1, got {conv.groups}")
    if in_channels < conv.in_channels:
        raise ValueError(f"Cannot adapt {conv.in_channels}-channel convolution to {in_channels} channels")
    if in_channels == conv.in_channels:
        return conv
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :conv.in_channels].copy_(conv.weight)
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class MobileNetV3Classifier(nn.Module):
    """MobileNetV3 adapted for RGB (3ch) or RGB+PiD (6ch) inputs."""

    def __init__(
        self,
        in_channels: int = 3,
        variant: str = "small",
        pretrained: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.variant = variant

        if variant == "small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = models.mobilenet_v3_small(weights=weights, dropout=dropout)
        elif variant == "large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            backbone = models.mobilenet_v3_large(weights=weights, dropout=dropout)
        else:
            raise ValueError(f"Unsupported MobileNetV3 variant: {variant!r}")

        backbone.features[0][0] = _adapt_first_conv(backbone.features[0][0], self.in_channels)
        last_in = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Linear(last_in, 1)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ShuffleNetV2Classifier(nn.Module):
    """ShuffleNetV2 adapted for RGB (3ch) or RGB+PiD (6ch) inputs."""

    def __init__(
        self,
        in_channels: int = 3,
        variant: str = "small",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.variant = variant

        if variant == "small":
            weights = models.ShuffleNet_V2_X0_5_Weights.DEFAULT if pretrained else None
            backbone = models.shufflenet_v2_x0_5(weights=weights)
        elif variant == "large":
            weights = models.ShuffleNet_V2_X1_5_Weights.DEFAULT if pretrained else None
            backbone = models.shufflenet_v2_x1_5(weights=weights)
        else:
            raise ValueError(f"Unsupported ShuffleNetV2 variant: {variant!r}")

        backbone.conv1[0] = _adapt_first_conv(backbone.conv1[0], self.in_channels)
        backbone.fc = nn.Linear(backbone.fc.in_features, 1)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class LightGBMClassifierWrapper:
    """Wrapper around lightgbm.LGBMClassifier with uniform save/predict interface."""

    def __init__(
        self,
        variant: str = "small",
        n_estimators: Optional[int] = None,
        learning_rate: float = 0.05,
        num_leaves: Optional[int] = None,
        max_depth: int = 8,
        n_jobs: int = 4,
        early_stopping_rounds: int = 50,
        random_state: int = 42,
        **extra_params: Any,
    ) -> None:
        if n_estimators is None:
            n_estimators = 100 if variant == "small" else 300
        if num_leaves is None:
            num_leaves = 31 if variant == "small" else 63
        self.variant = variant
        self.early_stopping_rounds = int(early_stopping_rounds)
        # Strip 'device' if passed as 'gpu' or enforce CPU
        extra = dict(extra_params)
        if "num_threads" in extra:
            n_jobs = int(extra.pop("num_threads"))
        self.params: Dict[str, Any] = {
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "max_depth": int(max_depth),
            "n_jobs": int(n_jobs),
            "device": "cpu",
            "random_state": int(random_state),
            "verbose": -1,
            **extra,
        }
        self.model = lgb.LGBMClassifier(**self.params)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LightGBMClassifierWrapper":
        eval_set = [(X_val, y_val)] if (X_val is not None and y_val is not None) else None
        callbacks = (
            [lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False)]
            if (eval_set is not None and self.early_stopping_rounds > 0)
            else None
        )
        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            eval_metric="binary_logloss",
            callbacks=callbacks,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return 1D array of P(AI | X) in [0, 1]."""
        return self.model.predict_proba(X)[:, 1].astype(np.float64)


class XGBoostClassifierWrapper:
    """CPU-only XGBoost classifier wrapper with conservative resource settings."""

    def __init__(
        self,
        variant: str = "default",
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        max_bin: int = 256,
        n_jobs: int = 4,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        early_stopping_rounds: int = 50,
        random_state: int = 42,
        **extra_params: Any,
    ) -> None:
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for model_architecture='xgboost'. "
                "Install it with: pip install xgboost"
            ) from exc

        self.variant = variant
        self.early_stopping_rounds = int(early_stopping_rounds)
        extra = dict(extra_params)
        extra.pop("device", None)
        extra.pop("tree_method", None)
        self.params: Dict[str, Any] = {
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "max_depth": int(max_depth),
            "max_bin": int(max_bin),
            "tree_method": "hist",
            "device": "cpu",
            "n_jobs": int(n_jobs),
            "subsample": float(subsample),
            "colsample_bytree": float(colsample_bytree),
            "eval_metric": "logloss",
            "random_state": int(random_state),
            **extra,
        }
        self.model = xgb.XGBClassifier(**self.params)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "XGBoostClassifierWrapper":
        if X_val is not None and y_val is not None:
            if self.early_stopping_rounds > 0:
                self.model.set_params(early_stopping_rounds=self.early_stopping_rounds)
            self.model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_train, y_train, verbose=False)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return 1D array of P(AI | X) in [0, 1]."""
        return self.model.predict_proba(X)[:, 1].astype(np.float64)


class CatBoostClassifierWrapper:
    """CPU-only CatBoost classifier wrapper with conservative thread settings."""

    def __init__(
        self,
        variant: str = "default",
        iterations: int = 500,
        learning_rate: float = 0.05,
        depth: int = 6,
        thread_count: int = 4,
        early_stopping_rounds: int = 50,
        random_state: int = 42,
        **extra_params: Any,
    ) -> None:
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError(
                "catboost is an optional dependency and is not installed. "
                "Install it with: pip install catboost"
            ) from exc

        self.variant = variant
        self.early_stopping_rounds = int(early_stopping_rounds)
        extra = dict(extra_params)
        extra.pop("task_type", None)
        if "n_jobs" in extra:
            thread_count = int(extra.pop("n_jobs"))
        self.params: Dict[str, Any] = {
            "iterations": int(iterations),
            "learning_rate": float(learning_rate),
            "depth": int(depth),
            "task_type": "CPU",
            "thread_count": int(thread_count),
            "eval_metric": "Logloss",
            "random_seed": int(random_state),
            "verbose": False,
            **extra,
        }
        self.model = CatBoostClassifier(**self.params)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "CatBoostClassifierWrapper":
        if X_val is not None and y_val is not None:
            self.model.fit(
                X_train,
                y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=self.early_stopping_rounds if self.early_stopping_rounds > 0 else None,
                verbose=False,
            )
        else:
            self.model.fit(X_train, y_train, verbose=False)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return 1D array of P(AI | X) in [0, 1]."""
        return self.model.predict_proba(X)[:, 1].astype(np.float64)


class LogisticRegressionWrapper:
    """CPU Logistic Regression baseline with train-only StandardScaler and validation C selection."""

    def __init__(
        self,
        variant: str = "default",
        c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
        max_iter: int = 1000,
        random_state: int = 42,
        **extra_params: Any,
    ) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        self.variant = variant
        self.c_grid = [float(c) for c in c_grid]
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.params: Dict[str, Any] = {
            "c_grid": self.c_grid,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            **extra_params,
        }
        self.scaler = StandardScaler()
        self.model: Optional[LogisticRegression] = None
        self.best_C: Optional[float] = None
        self.val_curve: List[Dict[str, float]] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LogisticRegressionWrapper":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss

        X_tr_scaled = self.scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
        y_tr = np.asarray(y_train, dtype=np.int64)

        self.val_curve = []
        if X_val is not None and y_val is not None:
            X_va_scaled = self.scaler.transform(np.asarray(X_val, dtype=np.float64))
            y_va = np.asarray(y_val, dtype=np.int64)
            best_loss = float("inf")
            best_model = None
            best_c = self.c_grid[0]
            for c_val in self.c_grid:
                clf = LogisticRegression(
                    C=float(c_val),
                    max_iter=self.max_iter,
                    solver="lbfgs",
                    random_state=self.random_state,
                )
                clf.fit(X_tr_scaled, y_tr)
                probs = clf.predict_proba(X_va_scaled)[:, 1]
                loss = float(log_loss(y_va, probs, labels=[0, 1]))
                self.val_curve.append({"C": float(c_val), "val_loss": loss})
                if loss < best_loss:
                    best_loss = loss
                    best_model = clf
                    best_c = float(c_val)
            self.model = best_model
            self.best_C = best_c
        else:
            c_val = 1.0 if 1.0 in self.c_grid else self.c_grid[0]
            clf = LogisticRegression(
                C=float(c_val),
                max_iter=self.max_iter,
                solver="lbfgs",
                random_state=self.random_state,
            )
            clf.fit(X_tr_scaled, y_tr)
            self.model = clf
            self.best_C = float(c_val)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return 1D array of P(AI | X) in [0, 1]."""
        if self.model is None:
            raise RuntimeError("LogisticRegressionWrapper must be fitted before predict_proba().")
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return self.model.predict_proba(X_scaled)[:, 1].astype(np.float64)


def build_model(config: ExperimentConfig, input_dim: Optional[int] = None) -> Any:
    """Instantiate model from ExperimentConfig."""
    arch = config.model_architecture
    variant = config.model_variant
    params = dict(config.model_params)

    if config.pipeline == "forensic":
        if arch == "lightgbm":
            return LightGBMClassifierWrapper(
                variant=variant,
                random_state=config.seed,
                **params,
            )
        if arch == "xgboost":
            return XGBoostClassifierWrapper(
                variant=variant,
                random_state=config.seed,
                **params,
            )
        if arch == "catboost":
            return CatBoostClassifierWrapper(
                variant=variant,
                random_state=config.seed,
                **params,
            )
        if arch == "logistic_regression":
            return LogisticRegressionWrapper(
                variant=variant,
                random_state=config.seed,
                **params,
            )
        if arch == "tiny_mlp":
            if input_dim is None:
                raise ValueError("input_dim is required to build TinyMLP.")
            default_hidden = [64, 32] if variant == "small" else [256, 128, 64]
            return TinyMLP(
                input_dim=input_dim,
                hidden_dims=params.get("hidden_dims", default_hidden),
                dropout=params.get("dropout", 0.2),
            )
        raise ValueError(f"Unsupported forensic architecture: {arch!r}")

    if config.pipeline == "rgb":
        input_kind = resolve_input_kind(config.feature_representation)
        in_channels = INPUT_CHANNELS[input_kind]
        if arch == "mobilenet_v3":
            return MobileNetV3Classifier(
                in_channels=in_channels,
                variant=variant if variant in ("small", "large") else "small",
                pretrained=params.get("pretrained", False),
                dropout=params.get("dropout", 0.2),
            )
        if arch == "shufflenet_v2":
            return ShuffleNetV2Classifier(
                in_channels=in_channels,
                variant=variant if variant in ("small", "large") else "small",
                pretrained=params.get("pretrained", False),
            )
        raise ValueError(f"Unsupported RGB architecture: {arch!r}")

    raise ValueError(
        f"build_model does not handle pipeline '{config.pipeline}' "
        "(AE v2 uses src.ae.run_pipeline)."
    )
