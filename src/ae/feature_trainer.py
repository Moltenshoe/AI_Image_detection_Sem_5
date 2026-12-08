"""Block 3 — Feature-Space Autoencoder Training Pipeline (Branch B3).

Independently trains Real Feature AE (label_a == 0) and AI Feature AE
(label_a == 1) on frozen backbone feature representations with separate
hyperparameters, optimizers, schedulers, checkpoints, and RNG state persistence.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.materializer import PREPROCESSING_VERSION
from src.training.resource_safety import (
    MemoryGuard,
    ResourceLimitError,
    atomic_torch_save,
    atomic_write_json,
)

from .feature_extractor import FeatureExtractorConfig
from .feature_model import FeatureAEConfig, FeatureAutoencoder
from .trainer import resolve_device, set_seed


def _unpack_feature_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        return batch["feature"], torch.as_tensor(batch["label_a"])
    if isinstance(batch, (tuple, list)):
        return batch[0], torch.as_tensor(batch[1])
    raise TypeError(f"Unsupported feature batch type: {type(batch)}")


@dataclass
class FeatureTrainConfig:
    """Serializable training configuration tailored to compact 1D feature AEs."""

    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 100
    early_stopping_patience: int = 10
    scheduler_factor: float = 0.5
    scheduler_patience: int = 4
    min_lr: float = 1e-6
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureTrainConfig":
        return cls(**data)


class FeatureAETrainer:
    """Independent trainer for a single class-specific FeatureAutoencoder."""

    def __init__(
        self,
        model: FeatureAutoencoder,
        target_class: Union[str, int],
        train_config: Optional[FeatureTrainConfig] = None,
        checkpoint_dir: Optional[str] = None,
        extractor_config: Optional[FeatureExtractorConfig] = None,
        memory_guard: Optional[MemoryGuard] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        if target_class in ("real", 0):
            self.target_class_name = "real"
            self.target_label = 0
        elif target_class in ("ai", 1):
            self.target_class_name = "ai"
            self.target_label = 1
        else:
            raise ValueError(f"Invalid target_class: {target_class!r}")

        self.config = train_config if train_config is not None else FeatureTrainConfig()
        self.device = resolve_device(self.config.device)
        self.extractor_config = (
            extractor_config
            if extractor_config is not None
            else FeatureExtractorConfig(
                backbone_name="mobilenet_v3_small"
                if model.config.input_dim == 576
                else "mobilenet_v3_large",
                feature_dim=model.config.input_dim,
            )
        )

        self.model = model.to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=self.config.scheduler_factor,
            patience=self.config.scheduler_patience,
            min_lr=self.config.min_lr,
        )

        self.checkpoint_dir = checkpoint_dir
        self.memory_guard = memory_guard
        self.progress_callback = progress_callback
        if self.checkpoint_dir is not None:
            os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.history: List[Dict[str, Any]] = []
        self.best_val_loss: float = float("inf")
        self.best_epoch: int = 0
        self.epochs_without_improvement: int = 0
        self.current_epoch: int = 0
        self.optimizer_steps: int = 0
        self.samples_seen: int = 0

    def _validate_class_purity(self, labels: torch.Tensor, stage: str) -> None:
        if not torch.all(labels == self.target_label):
            found = sorted(set(int(v) for v in labels.tolist()))
            raise ValueError(
                f"Class purity violation in {self.target_class_name} Feature AE ({stage}): "
                f"expected label_a == {self.target_label}, found {found}."
            )

    def train_one_epoch(self, train_loader: DataLoader) -> Tuple[float, int]:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            feats, labels = _unpack_feature_batch(batch)
            self._validate_class_purity(labels, stage="train")

            feats = feats.to(self.device, non_blocking=self.device.type == "cuda").float()
            bsz = feats.size(0)

            self.optimizer.zero_grad(set_to_none=True)
            recons = self.model(feats)
            loss = self.criterion(recons, feats)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss ({loss.item()}) in "
                    f"{self.target_class_name} Feature AE at epoch {self.current_epoch}."
                )

            loss.backward()
            if self.config.grad_clip is not None and self.config.grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Non-finite gradient norm in {self.target_class_name} Feature AE "
                        f"at epoch {self.current_epoch}."
                    )

            self.optimizer.step()
            self.optimizer_steps += 1
            self.samples_seen += bsz
            total_loss += float(loss.detach().item()) * bsz
            total_samples += bsz

        if total_samples == 0:
            raise ValueError("train_loader yielded 0 samples.")
        return total_loss / total_samples, total_samples

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Tuple[float, int]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        for batch in val_loader:
            feats, labels = _unpack_feature_batch(batch)
            self._validate_class_purity(labels, stage="validation")

            feats = feats.to(self.device, non_blocking=self.device.type == "cuda").float()
            bsz = feats.size(0)
            recons = self.model(feats)
            loss = self.criterion(recons, feats)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite validation loss ({loss.item()}) in "
                    f"{self.target_class_name} Feature AE at epoch {self.current_epoch}."
                )

            total_loss += float(loss.item()) * bsz
            total_samples += bsz

        if total_samples == 0:
            raise ValueError("val_loader yielded 0 samples.")
        return total_loss / total_samples, total_samples

    def build_checkpoint_payload(self, epoch: int) -> Dict[str, Any]:
        rng_state: Dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_state["cuda"] = torch.cuda.get_rng_state_all()

        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "rng_state": rng_state,
            "model_config": self.model.config.to_dict(),
            "train_config": self.config.to_dict(),
            "actual_batch_size": int(self.config.batch_size),
            "seed": self.config.seed,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "epoch": epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
            "optimizer_steps": self.optimizer_steps,
            "samples_seen": self.samples_seen,
            "preprocessing_version": PREPROCESSING_VERSION,
            "backbone_name": self.extractor_config.backbone_name,
            "weights_id": self.extractor_config.weights_id,
            "feature_dim": self.extractor_config.feature_dim,
            "preprocessing_config": self.extractor_config.preprocessing_config,
            "extractor_version": self.extractor_config.extractor_version,
            "extractor_config": self.extractor_config.to_dict(),
            "dataset_split": "train",
            "target_class": self.target_class_name,
            "target_label": self.target_label,
            "history": self.history,
        }

    def save_checkpoint(self, path: str, epoch: int) -> str:
        return atomic_torch_save(self.build_checkpoint_payload(epoch), path)

    def load_checkpoint(self, path: str, load_optimizer: bool = True) -> Dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("target_class") not in (None, self.target_class_name):
            raise ValueError(
                f"Checkpoint target_class mismatch: expected {self.target_class_name!r}, "
                f"got {payload.get('target_class')!r}."
            )
        if payload.get("preprocessing_version") not in (None, PREPROCESSING_VERSION):
            raise ValueError(
                f"Checkpoint preprocessing_version mismatch: expected {PREPROCESSING_VERSION!r}, "
                f"got {payload.get('preprocessing_version')!r}."
            )
        if payload.get("backbone_name") not in (None, self.extractor_config.backbone_name):
            raise ValueError(
                f"Checkpoint backbone_name mismatch: expected {self.extractor_config.backbone_name!r}, "
                f"got {payload.get('backbone_name')!r}."
            )
        if "model_config" in payload and payload["model_config"] != self.model.config.to_dict():
            raise ValueError("Checkpoint model_config does not match current FeatureAutoencoder.")
        self.model.load_state_dict(payload["model_state_dict"])
        if load_optimizer:
            if "optimizer_state_dict" in payload:
                self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            if "scheduler_state_dict" in payload:
                self.scheduler.load_state_dict(payload["scheduler_state_dict"])
            if "rng_state" in payload:
                rng = payload["rng_state"]
                if "python" in rng:
                    random.setstate(rng["python"])
                if "numpy" in rng:
                    np.random.set_state(rng["numpy"])
                if "torch" in rng:
                    torch.set_rng_state(rng["torch"])
                if "cuda" in rng and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(rng["cuda"])

        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        self.best_epoch = int(payload.get("best_epoch", 0))
        self.current_epoch = int(payload.get("epoch", 0))
        self.epochs_without_improvement = int(payload.get("epochs_without_improvement", 0))
        self.optimizer_steps = int(payload.get("optimizer_steps", 0))
        self.samples_seen = int(payload.get("samples_seen", 0))
        self.history = list(payload.get("history", []))
        return payload

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_from: Optional[str] = None,
    ) -> Dict[str, Any]:
        start_epoch = 1
        if resume_from is not None and os.path.isfile(resume_from):
            self.load_checkpoint(resume_from, load_optimizer=True)
            start_epoch = self.current_epoch + 1
        else:
            set_seed(self.config.seed)

        best_ckpt_path = (
            os.path.join(self.checkpoint_dir, f"{self.target_class_name}_feature_ae_best.pt")
            if self.checkpoint_dir is not None
            else None
        )
        last_ckpt_path = (
            os.path.join(self.checkpoint_dir, f"{self.target_class_name}_feature_ae_last.pt")
            if self.checkpoint_dir is not None
            else None
        )

        for epoch in range(start_epoch, self.config.max_epochs + 1):
            if self.memory_guard is not None:
                self.memory_guard.check_ram(stage=f"fae_{self.target_class_name}_epoch_{epoch}")
                self.memory_guard.check_vram(self.device, stage=f"fae_{self.target_class_name}_epoch_{epoch}")
            self.current_epoch = epoch
            t0 = time.perf_counter()

            try:
                train_loss, n_train = self.train_one_epoch(train_loader)
                val_loss, n_val = self.validate(val_loader)
            except (torch.cuda.OutOfMemoryError, ResourceLimitError):
                if last_ckpt_path is not None and self.history:
                    self.save_checkpoint(last_ckpt_path, int(self.history[-1]["epoch"]))
                if self.checkpoint_dir is not None and self.history:
                    atomic_write_json(
                        self.history,
                        os.path.join(self.checkpoint_dir, f"{self.target_class_name}_feature_ae_history.json"),
                    )
                MemoryGuard.release(self.device)
                raise

            self.scheduler.step(val_loss)

            current_lr = float(self.optimizer.param_groups[0]["lr"])
            elapsed = time.perf_counter() - t0

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": current_lr,
                "num_train_samples": n_train,
                "num_val_samples": n_val,
                "optimizer_steps": self.optimizer_steps,
                "samples_seen": self.samples_seen,
                "epoch_seconds": round(elapsed, 4),
            }
            self.history.append(record)

            best_updated = val_loss < self.best_val_loss
            if best_updated:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                if best_ckpt_path is not None:
                    self.save_checkpoint(best_ckpt_path, epoch)
            else:
                self.epochs_without_improvement += 1

            if last_ckpt_path is not None:
                self.save_checkpoint(last_ckpt_path, epoch)

            if self.progress_callback is not None:
                epoch_durations = [float(item.get("epoch_seconds", 0.0)) for item in self.history]
                avg_epoch_seconds = sum(epoch_durations) / max(len(epoch_durations), 1)
                self.progress_callback({
                    **record,
                    "epoch_number": epoch,
                    "total_epochs": self.config.max_epochs,
                    "best_epoch": self.best_epoch,
                    "epochs_without_improvement": self.epochs_without_improvement,
                    "early_stopping_patience": self.config.early_stopping_patience,
                    "epochs_remaining": max(0, self.config.max_epochs - epoch),
                    "estimated_remaining_sec": avg_epoch_seconds * max(0, self.config.max_epochs - epoch),
                    "best_checkpoint_saved": best_updated,
                    "resources": self.memory_guard.snapshot(device=self.device) if self.memory_guard else {},
                })

            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                break

        if self.checkpoint_dir is not None:
            history_path = os.path.join(
                self.checkpoint_dir, f"{self.target_class_name}_feature_ae_history.json"
            )
            atomic_write_json(self.history, history_path)

        return {
            "target_class": self.target_class_name,
            "target_label": self.target_label,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "epochs_ran": len(self.history),
            "optimizer_steps": self.optimizer_steps,
            "samples_seen": self.samples_seen,
            "best_checkpoint_path": best_ckpt_path,
            "history": self.history,
        }


def load_feature_ae_from_checkpoint(
    checkpoint_path: str, device: str = "auto"
) -> Tuple[FeatureAutoencoder, Dict[str, Any]]:
    target_device = resolve_device(device)
    payload = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    model_cfg = FeatureAEConfig.from_dict(payload["model_config"])
    model = FeatureAutoencoder(model_cfg).to(target_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload
