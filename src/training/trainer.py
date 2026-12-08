"""Phase 4 — Reusable Training Infrastructure for Forensic & RGB Pipelines.

Supports:
- PyTorchTrainer (TinyMLP, MobileNetV3, ShuffleNetV2) with AMP, deterministic seeds,
  gradient clipping, LR scheduling, early stopping, best/last checkpointing, and
  safe interrupted-training resumption.
- LightGBMTrainer for tabular forensic models with uniform checkpoint/history output.
- Strict train/validation isolation (test split is never touched during training).
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.experiments.config import (
    ExperimentConfig,
    validate_checkpoint_compatibility,
)
from src.training.resource_safety import (
    MemoryGuard,
    ResourceLimitError,
    atomic_torch_save,
    atomic_write_json,
)
from .models import LightGBMClassifierWrapper


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _unpack_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        return batch["image"], torch.as_tensor(batch["label_a"])
    if isinstance(batch, (tuple, list)):
        return batch[0], torch.as_tensor(batch[1])
    raise TypeError(f"Unsupported batch type: {type(batch)}")


def _assert_not_test_loader(loader: DataLoader, role: str) -> None:
    ds = loader.dataset
    split = getattr(ds, "split", None)
    if split == "test":
        raise ValueError(f"Test dataset cannot be passed as '{role}' during training.")


class PyTorchTrainer:
    """Unified trainer for PyTorch binary classifiers (TinyMLP, MobileNetV3, ShuffleNetV2)."""

    def __init__(
        self,
        model: nn.Module,
        config: ExperimentConfig,
        device: str = "auto",
        extra_metadata: Optional[Dict[str, Any]] = None,
        memory_guard: Optional[MemoryGuard] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.extra_metadata = dict(extra_metadata or {})
        self.memory_guard = memory_guard
        self.progress_callback = progress_callback
        self.criterion = nn.BCEWithLogitsLoss()

        opt_cfg = config.optimizer
        opt_name = opt_cfg.get("name", "adamw").lower()
        lr = float(opt_cfg.get("lr", 1e-3))
        wd = float(opt_cfg.get("weight_decay", 1e-4))
        if opt_name == "adamw":
            self.optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=wd
            )
        elif opt_name == "adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=wd
            )
        elif opt_name == "sgd":
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=float(opt_cfg.get("momentum", 0.9)),
                weight_decay=wd,
            )
        else:
            raise ValueError(f"Unsupported optimizer '{opt_name}'.")

        sched_cfg = config.scheduler
        sched_name = sched_cfg.get("name", "reduce_on_plateau").lower()
        if sched_name == "reduce_on_plateau":
            self.scheduler: Optional[Any] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=float(sched_cfg.get("factor", 0.5)),
                patience=int(sched_cfg.get("patience", 4)),
                min_lr=float(sched_cfg.get("min_lr", 1e-6)),
            )
        elif sched_name == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, config.max_epochs),
                eta_min=float(sched_cfg.get("min_lr", 1e-6)),
            )
        elif sched_name == "none":
            self.scheduler = None
        else:
            raise ValueError(f"Unsupported scheduler '{sched_name}'.")
        self._sched_name = sched_name

        self.use_amp = bool(config.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        os.makedirs(config.output_dir, exist_ok=True)
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        self.best_ckpt_path = os.path.join(config.checkpoint_dir, "best_checkpoint.pt")
        self.last_ckpt_path = os.path.join(config.checkpoint_dir, "last_checkpoint.pt")
        self.history_path = os.path.join(config.output_dir, "training_history.json")
        self.config_path = os.path.join(config.output_dir, "config.json")

        self.history: List[Dict[str, Any]] = []
        self.best_val_loss: float = float("inf")
        self.best_epoch: int = -1
        self.start_epoch: int = 0
        self.optimizer_steps: int = 0
        self.samples_seen: int = 0
        self._no_improve_count: int = 0

    def _checkpoint_payload(self, epoch: int) -> Dict[str, Any]:
        rng_state: Dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_state["cuda"] = torch.cuda.get_rng_state_all()

        payload: Dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict(),
            "rng_state": rng_state,
            "actual_batch_size": int(self.config.batch_size),
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "optimizer_steps": self.optimizer_steps,
            "samples_seen": self.samples_seen,
            "no_improve_count": self._no_improve_count,
            "history": self.history,
            "config": self.config.to_dict(),
            "checkpoint_compatibility_key": self.config.checkpoint_compatibility_key(),
            "pipeline": self.config.pipeline,
            "resolution": self.config.resolution,
            "model_architecture": self.config.model_architecture,
            "model_variant": self.config.model_variant,
            "dataset_version": self.config.dataset_version,
            "preprocessing_version": self.config.preprocessing_version,
            "extra_metadata": self.extra_metadata,
        }
        return payload

    def load_checkpoint(self, path: str, load_trainer_state: bool = True) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        validate_checkpoint_compatibility(ckpt, self.config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if load_trainer_state:
            if ckpt.get("optimizer_state_dict") is not None:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if ckpt.get("scaler_state_dict") is not None:
                self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            if "rng_state" in ckpt:
                rng = ckpt["rng_state"]
                if "python" in rng:
                    random.setstate(rng["python"])
                if "numpy" in rng:
                    np.random.set_state(rng["numpy"])
                # RNG states must be CPU ByteTensors; map_location=self.device may
                # have moved them to CUDA during torch.load.
                if "torch" in rng:
                    torch_state = rng["torch"]
                    torch.set_rng_state(
                        torch_state.cpu() if torch.is_tensor(torch_state) else torch_state
                    )
                if "cuda" in rng and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(
                        [s.cpu() if torch.is_tensor(s) else s for s in rng["cuda"]]
                    )
            self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            self.best_epoch = int(ckpt.get("best_epoch", -1))
            self.optimizer_steps = int(ckpt.get("optimizer_steps", 0))
            self.samples_seen = int(ckpt.get("samples_seen", 0))
            self._no_improve_count = int(ckpt.get("no_improve_count", 0))
            self.history = list(ckpt.get("history", []))
            self.start_epoch = int(ckpt["epoch"]) + 1
        return ckpt

    def _run_epoch(self, loader: DataLoader, training: bool) -> float:
        self.model.train(training)
        total_loss = 0.0
        total_items = 0

        for batch in loader:
            inputs, labels = _unpack_batch(batch)
            inputs = inputs.to(self.device, non_blocking=True)
            targets = labels.to(self.device, dtype=torch.float32, non_blocking=True).unsqueeze(1)

            if training:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(inputs)
                    loss = self.criterion(logits, targets)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer_steps += 1
                self.samples_seen += inputs.size(0)
            else:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=self.use_amp):
                        logits = self.model(inputs)
                        loss = self.criterion(logits, targets)

            bs = inputs.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs

        return total_loss / max(total_items, 1)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume: bool = False,
    ) -> Dict[str, Any]:
        _assert_not_test_loader(train_loader, "train_loader")
        _assert_not_test_loader(val_loader, "val_loader")
        set_seed(self.config.seed)
        self.config.save(self.config_path)

        if resume and os.path.isfile(self.last_ckpt_path):
            self.load_checkpoint(self.last_ckpt_path, load_trainer_state=True)

        es_cfg = self.config.early_stopping
        patience = int(es_cfg.get("patience", 8))
        min_delta = float(es_cfg.get("min_delta", 1e-5))

        for epoch in range(self.start_epoch, self.config.max_epochs):
            if self.memory_guard is not None:
                self.memory_guard.check_ram(stage=f"pytorch_epoch_{epoch}_start")
                self.memory_guard.check_vram(self.device, stage=f"pytorch_epoch_{epoch}_start")

            t0 = time.perf_counter()
            try:
                train_loss = self._run_epoch(train_loader, training=True)
                val_loss = self._run_epoch(val_loader, training=False)
            except (torch.cuda.OutOfMemoryError, ResourceLimitError):
                if self.history:
                    last_ep = int(self.history[-1]["epoch"])
                    atomic_torch_save(self._checkpoint_payload(last_ep), self.last_ckpt_path)
                    atomic_write_json(self.history, self.history_path)
                MemoryGuard.release(self.device)
                raise
            duration = time.perf_counter() - t0

            if self.scheduler is not None:
                if self._sched_name == "reduce_on_plateau":
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            current_lr = float(self.optimizer.param_groups[0]["lr"])
            record = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "lr": current_lr,
                "epoch_duration_sec": round(duration, 4),
                "optimizer_steps": int(self.optimizer_steps),
                "samples_seen": int(self.samples_seen),
                "resources": self.memory_guard.snapshot(device=self.device) if self.memory_guard else {},
            }
            self.history.append(record)

            best_updated = val_loss < self.best_val_loss - min_delta
            if best_updated:
                self.best_val_loss = float(val_loss)
                self.best_epoch = epoch
                self._no_improve_count = 0
                atomic_torch_save(self._checkpoint_payload(epoch), self.best_ckpt_path)
            else:
                self._no_improve_count += 1

            atomic_torch_save(self._checkpoint_payload(epoch), self.last_ckpt_path)
            atomic_write_json(self.history, self.history_path)

            if self.progress_callback is not None:
                durations = [float(item.get("epoch_duration_sec", 0.0)) for item in self.history]
                avg_epoch_sec = sum(durations) / max(len(durations), 1)
                event = {
                    **record,
                    "epoch_number": epoch + 1,
                    "total_epochs": self.config.max_epochs,
                    "best_epoch": self.best_epoch,
                    "epochs_without_improvement": self._no_improve_count,
                    "early_stopping_patience": patience,
                    "epochs_remaining": max(0, self.config.max_epochs - epoch - 1),
                    "estimated_remaining_sec": avg_epoch_sec * max(0, self.config.max_epochs - epoch - 1),
                    "train_samples_per_epoch": len(train_loader.dataset),
                    "checkpoint_status": "best_and_last_saved" if best_updated else "last_saved",
                    "resources": record["resources"],
                }
                self.progress_callback(event)

            if self._no_improve_count >= patience:
                break

        return {
            "experiment_id": self.config.experiment_id,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "epochs_run": len(self.history),
            "optimizer_steps": self.optimizer_steps,
            "samples_seen": self.samples_seen,
            "best_checkpoint": self.best_ckpt_path,
            "last_checkpoint": self.last_ckpt_path,
            "history_path": self.history_path,
        }


def _atomic_torch_save(payload: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_json_dump(data: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


class TabularForensicTrainer:
    """Unified trainer for CPU tabular forensic models (LightGBM, XGBoost, CatBoost, LogisticRegression)."""

    def __init__(
        self,
        model: Any,
        config: ExperimentConfig,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.config = config
        self.extra_metadata = dict(extra_metadata or {})
        os.makedirs(config.output_dir, exist_ok=True)
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        self.best_ckpt_path = os.path.join(config.checkpoint_dir, "best_checkpoint.pt")
        self.last_ckpt_path = os.path.join(config.checkpoint_dir, "last_checkpoint.pt")
        self.history_path = os.path.join(config.output_dir, "training_history.json")
        self.config_path = os.path.join(config.output_dir, "config.json")

    def _extract_metrics_and_history(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        duration: float,
        n_train: int,
    ) -> Tuple[float, int, List[Dict[str, Any]]]:
        from sklearn.metrics import log_loss

        arch = self.config.model_architecture
        val_probs = np.clip(self.model.predict_proba(X_val), 1e-7, 1.0 - 1e-7)
        computed_val_loss = float(log_loss(y_val, val_probs, labels=[0, 1]))

        if arch == "lightgbm":
            evals = getattr(self.model.model, "evals_result_", {}) or {}
            val_losses = evals.get("valid_0", {}).get("binary_logloss", [])
            best_val_loss = float(min(val_losses)) if val_losses else computed_val_loss
            best_iter = getattr(self.model.model, "best_iteration_", None)
            n_steps = int(best_iter) if (best_iter is not None and best_iter > 0) else int(self.model.model.n_estimators)
            lr = float(self.model.params.get("learning_rate", 0.05))
            history = [
                {
                    "epoch": 0,
                    "train_loss": float("nan"),
                    "val_loss": best_val_loss,
                    "lr": lr,
                    "epoch_duration_sec": round(duration, 4),
                    "optimizer_steps": n_steps,
                    "samples_seen": int(n_train),
                }
            ]
            return best_val_loss, n_steps, history

        if arch == "xgboost":
            evals = getattr(self.model.model, "evals_result", lambda: {})() or {}
            val_losses = evals.get("validation_0", {}).get("logloss", [])
            best_val_loss = float(min(val_losses)) if val_losses else computed_val_loss
            best_iter = getattr(self.model.model, "best_iteration", None)
            n_steps = int(best_iter) + 1 if best_iter is not None else int(self.model.params.get("n_estimators", 300))
            lr = float(self.model.params.get("learning_rate", 0.05))
            history = [
                {
                    "epoch": 0,
                    "train_loss": float("nan"),
                    "val_loss": best_val_loss,
                    "lr": lr,
                    "epoch_duration_sec": round(duration, 4),
                    "optimizer_steps": n_steps,
                    "samples_seen": int(n_train),
                }
            ]
            return best_val_loss, n_steps, history

        if arch == "catboost":
            get_best_score = getattr(self.model.model, "get_best_score", None)
            best_scores = get_best_score() if callable(get_best_score) else {}
            val_dict = best_scores.get("validation", {}) if isinstance(best_scores, dict) else {}
            best_val_loss = float(val_dict.get("Logloss", computed_val_loss))
            get_best_iter = getattr(self.model.model, "get_best_iteration", None)
            best_iter = get_best_iter() if callable(get_best_iter) else None
            n_steps = int(best_iter) + 1 if (best_iter is not None and best_iter >= 0) else int(self.model.params.get("iterations", 500))
            lr = float(self.model.params.get("learning_rate", 0.05))
            history = [
                {
                    "epoch": 0,
                    "train_loss": float("nan"),
                    "val_loss": best_val_loss,
                    "lr": lr,
                    "epoch_duration_sec": round(duration, 4),
                    "optimizer_steps": n_steps,
                    "samples_seen": int(n_train),
                }
            ]
            return best_val_loss, n_steps, history

        if arch == "logistic_regression":
            val_curve = getattr(self.model, "val_curve", [])
            best_c = getattr(self.model, "best_C", None)
            history = [
                {
                    "epoch": idx,
                    "C": rec["C"],
                    "train_loss": float("nan"),
                    "val_loss": rec["val_loss"],
                    "lr": 0.0,
                    "epoch_duration_sec": round(duration / max(len(val_curve), 1), 4),
                    "optimizer_steps": int(getattr(self.model.model, "n_iter_", [1])[0]),
                    "samples_seen": int(n_train),
                    "selected": (rec["C"] == best_c),
                }
                for idx, rec in enumerate(val_curve)
            ] or [
                {
                    "epoch": 0,
                    "C": best_c,
                    "train_loss": float("nan"),
                    "val_loss": computed_val_loss,
                    "lr": 0.0,
                    "epoch_duration_sec": round(duration, 4),
                    "optimizer_steps": 1,
                    "samples_seen": int(n_train),
                }
            ]
            n_steps = int(getattr(self.model.model, "n_iter_", [1])[0])
            return computed_val_loss, n_steps, history

        return computed_val_loss, 1, [
            {
                "epoch": 0,
                "train_loss": float("nan"),
                "val_loss": computed_val_loss,
                "lr": 0.0,
                "epoch_duration_sec": round(duration, 4),
                "optimizer_steps": 1,
                "samples_seen": int(n_train),
            }
        ]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Dict[str, Any]:
        set_seed(self.config.seed)
        self.config.save(self.config_path)

        t0 = time.perf_counter()
        self.model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        duration = time.perf_counter() - t0

        best_val_loss, n_steps, history = self._extract_metrics_and_history(
            X_val, y_val, duration, len(y_train)
        )

        payload = {
            "model_wrapper": self.model,
            "best_val_loss": best_val_loss,
            "best_epoch": 0,
            "optimizer_steps": n_steps,
            "samples_seen": int(len(y_train)),
            "history": history,
            "config": self.config.to_dict(),
            "checkpoint_compatibility_key": self.config.checkpoint_compatibility_key(),
            "pipeline": self.config.pipeline,
            "resolution": self.config.resolution,
            "model_architecture": self.config.model_architecture,
            "model_variant": self.config.model_variant,
            "preprocessing_version": self.config.preprocessing_version,
            "extra_metadata": self.extra_metadata,
        }
        _atomic_torch_save(payload, self.best_ckpt_path)
        _atomic_torch_save(payload, self.last_ckpt_path)
        _atomic_json_dump(history, self.history_path)

        return {
            "experiment_id": self.config.experiment_id,
            "best_val_loss": best_val_loss,
            "best_epoch": 0,
            "epochs_run": len(history),
            "optimizer_steps": n_steps,
            "samples_seen": int(len(y_train)),
            "best_checkpoint": self.best_ckpt_path,
            "last_checkpoint": self.last_ckpt_path,
            "history_path": self.history_path,
        }


class LightGBMTrainer(TabularForensicTrainer):
    """Backward-compatible alias for TabularForensicTrainer."""
    pass
