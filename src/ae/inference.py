"""Block 3 — Dual Reconstruction and Asymmetric Scoring Inference.

Evaluates both independently trained autoencoders (Real AE and AI AE) on the
same unfiltered validation and test samples:
    error_real = mse(x, real_ae(x))
    error_ai   = mse(x, ai_ae(x))
    score      = log(error_real + epsilon) - log(error_ai + epsilon)

Positive score -> AI AE reconstructs better (lower MSE).
Negative score -> Real AE reconstructs better (lower MSE).
"""

from __future__ import annotations

import os
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.materializer import PREPROCESSING_VERSION

from .feature_extractor import FeatureExtractorConfig, MobileNetV3FeatureExtractor
from .feature_model import FeatureAEConfig, FeatureAutoencoder
from .model import CAEConfig, ConvolutionalAutoencoder
from .trainer import resolve_device


def compute_per_image_mse(
    x: torch.Tensor, recon: torch.Tensor
) -> torch.Tensor:
    """Compute per-image Mean Squared Error over (C, H, W) -> shape [B]."""
    return (x - recon).pow(2).mean(dim=(1, 2, 3))


def compute_per_feature_mse(
    feat: torch.Tensor, recon: torch.Tensor
) -> torch.Tensor:
    """Compute per-sample Mean Squared Error over feature dimension -> shape [B]."""
    return (feat - recon).pow(2).mean(dim=-1)


def compute_decision_score(
    error_real: torch.Tensor,
    error_ai: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Compute log-ratio reconstruction differential: log(e_real + eps) - log(e_ai + eps)."""
    return torch.log(error_real + epsilon) - torch.log(error_ai + epsilon)


def _unpack_eval_batch(
    batch: Any, default_split: str
) -> Tuple[torch.Tensor, List[int], List[int], List[str], List[str]]:
    """Extract images and identity metadata from dict-style or tuple-style batches."""
    if isinstance(batch, dict):
        images = batch["image"]
        labels = [int(v) for v in torch.as_tensor(batch["label_a"]).tolist()]
        sample_idxs = [int(v) for v in torch.as_tensor(batch["sample_idx"]).tolist()]
        image_ids = [str(v) for v in batch["image_id"]]
        splits = [str(v) for v in batch["split"]]
        return images, labels, sample_idxs, image_ids, splits

    if isinstance(batch, (tuple, list)):
        images = batch[0]
        labels = [int(v) for v in torch.as_tensor(batch[1]).tolist()]
        bsz = images.size(0)
        if len(batch) >= 3 and isinstance(batch[2], dict):
            meta = batch[2]
            sample_idxs = [
                int(v) for v in torch.as_tensor(meta["sample_idx"]).tolist()
            ]
            image_ids = [str(v) for v in meta["image_id"]]
            splits = (
                [str(v) for v in meta["split"]]
                if "split" in meta
                else [default_split] * bsz
            )
        else:
            sample_idxs = list(range(bsz))
            image_ids = [f"{default_split}_{i:06d}" for i in sample_idxs]
            splits = [default_split] * bsz
        return images, labels, sample_idxs, image_ids, splits

    raise TypeError(f"Unsupported batch type: {type(batch)}")


class DualAEInference:
    """Runs dual reconstruction inference using Real AE and AI AE on shared samples."""

    def __init__(
        self,
        real_ae: ConvolutionalAutoencoder,
        ai_ae: ConvolutionalAutoencoder,
        device: str = "auto",
        epsilon: float = 1e-8,
        use_amp: bool = True,
    ) -> None:
        self.device = resolve_device(device)
        self.epsilon = epsilon
        self.amp_enabled = bool(use_amp and self.device.type == "cuda")

        self.real_ae = real_ae.to(self.device).eval()
        self.ai_ae = ai_ae.to(self.device).eval()

    @torch.no_grad()
    def score_batch(
        self,
        images: torch.Tensor,
        return_residuals: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Compute per-image reconstruction errors, scores, and optional residuals."""
        x = images.to(self.device, non_blocking=self.device.type == "cuda")

        with torch.amp.autocast(
            device_type=self.device.type, enabled=self.amp_enabled
        ):
            recon_real = self.real_ae(x)
            recon_ai = self.ai_ae(x)

        x_f32 = x.float()
        recon_real_f32 = recon_real.float()
        recon_ai_f32 = recon_ai.float()

        error_real = compute_per_image_mse(x_f32, recon_real_f32)
        error_ai = compute_per_image_mse(x_f32, recon_ai_f32)
        score = compute_decision_score(error_real, error_ai, epsilon=self.epsilon)

        out: Dict[str, torch.Tensor] = {
            "error_real": error_real.cpu(),
            "error_ai": error_ai.cpu(),
            "score": score.cpu(),
        }
        if return_residuals:
            out["recon_real"] = recon_real_f32.cpu()
            out["recon_ai"] = recon_ai_f32.cpu()
            out["residual_real"] = torch.abs(x_f32 - recon_real_f32).cpu()
            out["residual_ai"] = torch.abs(x_f32 - recon_ai_f32).cpu()
        return out

    @torch.no_grad()
    def score_loader(
        self,
        eval_loader: DataLoader,
        default_split: str = "unknown",
    ) -> pd.DataFrame:
        """Score an entire evaluation DataLoader without retaining image tensors."""
        rows: List[Dict[str, Any]] = []

        for batch in eval_loader:
            images, labels, sample_idxs, image_ids, splits = _unpack_eval_batch(
                batch, default_split=default_split
            )
            batch_out = self.score_batch(images, return_residuals=False)
            e_real_list = batch_out["error_real"].tolist()
            e_ai_list = batch_out["error_ai"].tolist()
            score_list = batch_out["score"].tolist()

            for s_idx, img_id, sp, lbl, er, ea, sc in zip(
                sample_idxs,
                image_ids,
                splits,
                labels,
                e_real_list,
                e_ai_list,
                score_list,
            ):
                rows.append({
                    "sample_idx": s_idx,
                    "image_id": img_id,
                    "split": sp,
                    "label_a": lbl,
                    "error_real": float(er),
                    "error_ai": float(ea),
                    "score": float(sc),
                })

        return pd.DataFrame(rows)


class FeatureDualAEInference:
    """Runs dual reconstruction inference on 1D feature representations."""

    def __init__(
        self,
        real_feature_ae: FeatureAutoencoder,
        ai_feature_ae: FeatureAutoencoder,
        extractor: Optional[MobileNetV3FeatureExtractor] = None,
        device: str = "auto",
        epsilon: float = 1e-8,
    ) -> None:
        self.device = resolve_device(device)
        self.epsilon = epsilon
        self.real_feature_ae = real_feature_ae.to(self.device).eval()
        self.ai_feature_ae = ai_feature_ae.to(self.device).eval()
        self.extractor = extractor

    @torch.no_grad()
    def score_features(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = features.to(self.device, non_blocking=self.device.type == "cuda").float()
        recon_real = self.real_feature_ae(f)
        recon_ai = self.ai_feature_ae(f)
        err_real = compute_per_feature_mse(f, recon_real)
        err_ai = compute_per_feature_mse(f, recon_ai)
        score = compute_decision_score(err_real, err_ai, epsilon=self.epsilon)
        return {
            "error_feature_real": err_real.cpu(),
            "error_feature_ai": err_ai.cpu(),
            "score_feature": score.cpu(),
        }

    @torch.no_grad()
    def score_loader(
        self,
        eval_loader: DataLoader,
        default_split: str = "unknown",
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Score an image or feature DataLoader, returning (DataFrame, perf_stats)."""
        rows: List[Dict[str, Any]] = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()

        for batch in eval_loader:
            if isinstance(batch, dict) and "feature" in batch:
                feats = batch["feature"]
                labels = [int(v) for v in torch.as_tensor(batch["label_a"]).tolist()]
                sample_idxs = [int(v) for v in torch.as_tensor(batch["sample_idx"]).tolist()]
                image_ids = [str(v) for v in batch["image_id"]]
                splits = [str(v) for v in batch["split"]]
            else:
                if self.extractor is None:
                    raise ValueError(
                        "MobileNetV3FeatureExtractor is required when scoring image batches."
                    )
                images, labels, sample_idxs, image_ids, splits = _unpack_eval_batch(
                    batch, default_split=default_split
                )
                feats = self.extractor.extract(images)

            out = self.score_features(feats)
            for s_idx, img_id, sp, lbl, er, ea, sc in zip(
                sample_idxs,
                image_ids,
                splits,
                labels,
                out["error_feature_real"].tolist(),
                out["error_feature_ai"].tolist(),
                out["score_feature"].tolist(),
            ):
                rows.append({
                    "sample_idx": s_idx,
                    "image_id": img_id,
                    "split": sp,
                    "label_a": lbl,
                    "error_feature_real": float(er),
                    "error_feature_ai": float(ea),
                    "score_feature": float(sc),
                })

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        peak_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.device.type == "cuda"
            else 0.0
        )
        perf = {
            "num_samples": len(rows),
            "total_seconds": float(elapsed),
            "seconds_per_image": float(elapsed / max(len(rows), 1)),
            "peak_gpu_mb": float(peak_mb),
        }
        return pd.DataFrame(rows), perf


class HybridDetectorBundle:
    """Complete inference-ready Hybrid AE v2 detector bundle (4 AEs + backbone + fusion + threshold)."""

    def __init__(
        self,
        real_pixel_ae: ConvolutionalAutoencoder,
        ai_pixel_ae: ConvolutionalAutoencoder,
        real_feature_ae: FeatureAutoencoder,
        ai_feature_ae: FeatureAutoencoder,
        extractor: MobileNetV3FeatureExtractor,
        fusion_classifier: Any,
        threshold: float,
        epsilon: float = 1e-8,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.real_pixel_ae = real_pixel_ae
        self.ai_pixel_ae = ai_pixel_ae
        self.real_feature_ae = real_feature_ae
        self.ai_feature_ae = ai_feature_ae
        self.extractor = extractor
        self.fusion_classifier = fusion_classifier
        self.threshold = float(threshold)
        self.epsilon = float(epsilon)
        self.metadata = dict(metadata) if metadata is not None else {}

        if real_feature_ae.config.input_dim != extractor.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: extractor={extractor.feature_dim}, "
                f"real_feature_ae={real_feature_ae.config.input_dim}"
            )
        if ai_feature_ae.config.input_dim != extractor.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: extractor={extractor.feature_dim}, "
                f"ai_feature_ae={ai_feature_ae.config.input_dim}"
            )

    def save(self, path: str) -> str:
        """Save self-contained 5-model inference bundle (backbone + 4 AEs + fusion + threshold)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "extractor_state_dict": self.extractor.state_dict(),
            "extractor_config": self.extractor.config.to_dict(),
            "real_pixel_ae_state_dict": self.real_pixel_ae.state_dict(),
            "ai_pixel_ae_state_dict": self.ai_pixel_ae.state_dict(),
            "pixel_ae_config": self.real_pixel_ae.config.to_dict(),
            "real_feature_ae_state_dict": self.real_feature_ae.state_dict(),
            "ai_feature_ae_state_dict": self.ai_feature_ae.state_dict(),
            "feature_ae_config": self.real_feature_ae.config.to_dict(),
            "fusion_classifier_bytes": pickle.dumps(self.fusion_classifier),
            "threshold": self.threshold,
            "epsilon": self.epsilon,
            "preprocessing_version": PREPROCESSING_VERSION,
            "metadata": self.metadata,
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(
        cls,
        path: str,
        device: str = "auto",
        use_amp: bool = True,
    ) -> "HybridDetectorBundle":
        """Reconstruct complete Hybrid detector from saved bundle checkpoint."""
        dev = resolve_device(device)
        payload = torch.load(path, map_location=dev, weights_only=False)

        pix_cfg = CAEConfig.from_dict(payload["pixel_ae_config"])
        real_pixel_ae = ConvolutionalAutoencoder(pix_cfg).to(dev).eval()
        real_pixel_ae.load_state_dict(payload["real_pixel_ae_state_dict"])
        ai_pixel_ae = ConvolutionalAutoencoder(pix_cfg).to(dev).eval()
        ai_pixel_ae.load_state_dict(payload["ai_pixel_ae_state_dict"])

        ext_cfg = FeatureExtractorConfig.from_dict(payload["extractor_config"])
        extractor = MobileNetV3FeatureExtractor(
            backbone_name=ext_cfg.backbone_name,
            config=ext_cfg,
            device=str(dev),
            use_amp=use_amp,
        )
        if "extractor_state_dict" not in payload:
            raise KeyError("Hybrid bundle missing required 'extractor_state_dict'.")
        extractor.load_state_dict(payload["extractor_state_dict"], strict=True)

        feat_cfg = FeatureAEConfig.from_dict(payload["feature_ae_config"])
        real_feature_ae = FeatureAutoencoder(feat_cfg).to(dev).eval()
        real_feature_ae.load_state_dict(payload["real_feature_ae_state_dict"])
        ai_feature_ae = FeatureAutoencoder(feat_cfg).to(dev).eval()
        ai_feature_ae.load_state_dict(payload["ai_feature_ae_state_dict"])

        fusion_clf = pickle.loads(payload["fusion_classifier_bytes"])
        return cls(
            real_pixel_ae=real_pixel_ae,
            ai_pixel_ae=ai_pixel_ae,
            real_feature_ae=real_feature_ae,
            ai_feature_ae=ai_feature_ae,
            extractor=extractor,
            fusion_classifier=fusion_clf,
            threshold=float(payload["threshold"]),
            epsilon=float(payload.get("epsilon", 1e-8)),
            metadata=payload.get("metadata", {}),
        )

    @torch.no_grad()
    def predict_batch(
        self, images: torch.Tensor, device: str = "auto", use_amp: bool = True
    ) -> pd.DataFrame:
        """Run end-to-end hybrid inference on a batch of [B, 3, 256, 256] images."""
        infer = HybridAEInference(
            real_pixel_ae=self.real_pixel_ae,
            ai_pixel_ae=self.ai_pixel_ae,
            real_feature_ae=self.real_feature_ae,
            ai_feature_ae=self.ai_feature_ae,
            extractor=self.extractor,
            device=device if device != "auto" else str(self.extractor.device),
            epsilon=self.epsilon,
            use_amp=use_amp,
        )
        pix_out = infer.pixel_infer.score_batch(images, return_residuals=False)
        feats = self.extractor.extract(images)
        feat_out = infer.feature_infer.score_features(feats)

        df = pd.DataFrame({
            "error_pixel_real": pix_out["error_real"].numpy(),
            "error_pixel_ai": pix_out["error_ai"].numpy(),
            "score_pixel": pix_out["score"].numpy(),
            "error_feature_real": feat_out["error_feature_real"].numpy(),
            "error_feature_ai": feat_out["error_feature_ai"].numpy(),
            "score_feature": feat_out["score_feature"].numpy(),
        })
        probs = self.fusion_classifier.predict_proba(df)
        df["score_hybrid"] = probs
        df["prediction"] = (probs >= self.threshold).astype(int)
        return df

    @torch.no_grad()
    def score_loader(
        self,
        loader: Any,
        default_split: str = "validation",
        use_amp: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Score an entire DataLoader using the bundled Hybrid detector."""
        infer = HybridAEInference(
            real_pixel_ae=self.real_pixel_ae,
            ai_pixel_ae=self.ai_pixel_ae,
            real_feature_ae=self.real_feature_ae,
            ai_feature_ae=self.ai_feature_ae,
            extractor=self.extractor,
            device=str(self.extractor.device),
            epsilon=self.epsilon,
            use_amp=use_amp,
        )
        df, perf = infer.score_loader(loader, default_split=default_split)
        probs = self.fusion_classifier.predict_proba(df)
        df["score_hybrid"] = probs
        df["prediction"] = (probs >= self.threshold).astype(int)
        return df, perf

    @torch.no_grad()
    def score_loader(
        self,
        loader: Any,
        default_split: str = "validation",
        use_amp: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Score an entire DataLoader using the bundled Hybrid detector."""
        infer = HybridAEInference(
            real_pixel_ae=self.real_pixel_ae,
            ai_pixel_ae=self.ai_pixel_ae,
            real_feature_ae=self.real_feature_ae,
            ai_feature_ae=self.ai_feature_ae,
            extractor=self.extractor,
            device=str(self.extractor.device),
            epsilon=self.epsilon,
            use_amp=use_amp,
        )
        df, perf = infer.score_loader(loader, default_split=default_split)
        probs = self.fusion_classifier.predict_proba(df)
        df["score_hybrid"] = probs
        df["prediction"] = (probs >= self.threshold).astype(int)
        return df

    @torch.no_grad()
    def score_loader(
        self,
        loader: Any,
        default_split: str = "validation",
        use_amp: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Score an entire DataLoader using the bundled Hybrid detector."""
        infer = HybridAEInference(
            real_pixel_ae=self.real_pixel_ae,
            ai_pixel_ae=self.ai_pixel_ae,
            real_feature_ae=self.real_feature_ae,
            ai_feature_ae=self.ai_feature_ae,
            extractor=self.extractor,
            device=str(self.extractor.device),
            epsilon=self.epsilon,
            use_amp=use_amp,
        )
        df, perf = infer.score_loader(loader, default_split=default_split)
        probs = self.fusion_classifier.predict_proba(df)
        df["score_hybrid"] = probs
        df["prediction"] = (probs >= self.threshold).astype(int)
        return df, perf, perf


class HybridAEInference:
    """Runs both Pixel AEs and Feature AEs on identical shared evaluation samples."""

    def __init__(
        self,
        real_pixel_ae: ConvolutionalAutoencoder,
        ai_pixel_ae: ConvolutionalAutoencoder,
        real_feature_ae: FeatureAutoencoder,
        ai_feature_ae: FeatureAutoencoder,
        extractor: MobileNetV3FeatureExtractor,
        device: str = "auto",
        epsilon: float = 1e-8,
        use_amp: bool = True,
    ) -> None:
        self.device = resolve_device(device)
        self.pixel_infer = DualAEInference(
            real_ae=real_pixel_ae,
            ai_ae=ai_pixel_ae,
            device=device,
            epsilon=epsilon,
            use_amp=use_amp,
        )
        self.feature_infer = FeatureDualAEInference(
            real_feature_ae=real_feature_ae,
            ai_feature_ae=ai_feature_ae,
            extractor=extractor,
            device=device,
            epsilon=epsilon,
        )
        self.extractor = extractor

    @torch.no_grad()
    def score_loader(
        self,
        eval_loader: DataLoader,
        default_split: str = "unknown",
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Compute all 4 reconstruction errors and 2 log-ratio scores per image."""
        rows: List[Dict[str, Any]] = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()

        for batch in eval_loader:
            images, labels, sample_idxs, image_ids, splits = _unpack_eval_batch(
                batch, default_split=default_split
            )
            pix_out = self.pixel_infer.score_batch(images, return_residuals=False)
            feats = self.extractor.extract(images)
            feat_out = self.feature_infer.score_features(feats)

            for s_idx, img_id, sp, lbl, epr, epa, spix, efr, efa, sfeat in zip(
                sample_idxs,
                image_ids,
                splits,
                labels,
                pix_out["error_real"].tolist(),
                pix_out["error_ai"].tolist(),
                pix_out["score"].tolist(),
                feat_out["error_feature_real"].tolist(),
                feat_out["error_feature_ai"].tolist(),
                feat_out["score_feature"].tolist(),
            ):
                rows.append({
                    "sample_idx": s_idx,
                    "image_id": img_id,
                    "split": sp,
                    "label_a": lbl,
                    "error_pixel_real": float(epr),
                    "error_pixel_ai": float(epa),
                    "score_pixel": float(spix),
                    "error_feature_real": float(efr),
                    "error_feature_ai": float(efa),
                    "score_feature": float(sfeat),
                })

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        peak_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.device.type == "cuda"
            else 0.0
        )
        perf = {
            "num_samples": len(rows),
            "total_seconds": float(elapsed),
            "seconds_per_image": float(elapsed / max(len(rows), 1)),
            "peak_gpu_mb": float(peak_mb),
        }
        return pd.DataFrame(rows), perf


class HybridDetectorBundle:
    """Complete inference-ready Hybrid AE v2 detector bundle (4 AEs + backbone + fusion + threshold)."""

    def __init__(
        self,
        real_pixel_ae: ConvolutionalAutoencoder,
        ai_pixel_ae: ConvolutionalAutoencoder,
        real_feature_ae: FeatureAutoencoder,
        ai_feature_ae: FeatureAutoencoder,
        extractor: MobileNetV3FeatureExtractor,
        fusion_classifier: Any,
        threshold: float,
        epsilon: float = 1e-8,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.real_pixel_ae = real_pixel_ae
        self.ai_pixel_ae = ai_pixel_ae
        self.real_feature_ae = real_feature_ae
        self.ai_feature_ae = ai_feature_ae
        self.extractor = extractor
        self.fusion_classifier = fusion_classifier
        self.threshold = float(threshold)
        self.epsilon = float(epsilon)
        self.metadata = dict(metadata) if metadata is not None else {}

        if real_feature_ae.config.input_dim != extractor.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: extractor={extractor.feature_dim}, "
                f"real_feature_ae={real_feature_ae.config.input_dim}"
            )
        if ai_feature_ae.config.input_dim != extractor.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: extractor={extractor.feature_dim}, "
                f"ai_feature_ae={ai_feature_ae.config.input_dim}"
            )

    def save(self, path: str) -> str:
        """Save self-contained 5-model inference bundle (backbone + 4 AEs + fusion + threshold)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "extractor_state_dict": self.extractor.state_dict(),
            "extractor_config": self.extractor.config.to_dict(),
            "real_pixel_ae_state_dict": self.real_pixel_ae.state_dict(),
            "ai_pixel_ae_state_dict": self.ai_pixel_ae.state_dict(),
            "pixel_ae_config": self.real_pixel_ae.config.to_dict(),
            "real_feature_ae_state_dict": self.real_feature_ae.state_dict(),
            "ai_feature_ae_state_dict": self.ai_feature_ae.state_dict(),
            "feature_ae_config": self.real_feature_ae.config.to_dict(),
            "fusion_classifier_bytes": pickle.dumps(self.fusion_classifier),
            "threshold": self.threshold,
            "epsilon": self.epsilon,
            "preprocessing_version": PREPROCESSING_VERSION,
            "metadata": self.metadata,
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(
        cls,
        path: str,
        device: str = "auto",
        use_amp: bool = True,
    ) -> "HybridDetectorBundle":
        """Reconstruct complete Hybrid detector from saved bundle checkpoint."""
        dev = resolve_device(device)
        payload = torch.load(path, map_location=dev, weights_only=False)

        pix_cfg = CAEConfig.from_dict(payload["pixel_ae_config"])
        real_pixel_ae = ConvolutionalAutoencoder(pix_cfg).to(dev).eval()
        real_pixel_ae.load_state_dict(payload["real_pixel_ae_state_dict"])
        ai_pixel_ae = ConvolutionalAutoencoder(pix_cfg).to(dev).eval()
        ai_pixel_ae.load_state_dict(payload["ai_pixel_ae_state_dict"])

        ext_cfg = FeatureExtractorConfig.from_dict(payload["extractor_config"])
        extractor = MobileNetV3FeatureExtractor(
            backbone_name=ext_cfg.backbone_name,
            config=ext_cfg,
            device=str(dev),
            use_amp=use_amp,
        )
        if "extractor_state_dict" not in payload:
            raise KeyError("Hybrid bundle missing required 'extractor_state_dict'.")
        extractor.load_state_dict(payload["extractor_state_dict"], strict=True)

        feat_cfg = FeatureAEConfig.from_dict(payload["feature_ae_config"])
        real_feature_ae = FeatureAutoencoder(feat_cfg).to(dev).eval()
        real_feature_ae.load_state_dict(payload["real_feature_ae_state_dict"])
        ai_feature_ae = FeatureAutoencoder(feat_cfg).to(dev).eval()
        ai_feature_ae.load_state_dict(payload["ai_feature_ae_state_dict"])

        fusion_clf = pickle.loads(payload["fusion_classifier_bytes"])
        return cls(
            real_pixel_ae=real_pixel_ae,
            ai_pixel_ae=ai_pixel_ae,
            real_feature_ae=real_feature_ae,
            ai_feature_ae=ai_feature_ae,
            extractor=extractor,
            fusion_classifier=fusion_clf,
            threshold=float(payload["threshold"]),
            epsilon=float(payload.get("epsilon", 1e-8)),
            metadata=payload.get("metadata", {}),
        )

    @torch.no_grad()
    def predict_batch(
        self, images: torch.Tensor, device: str = "auto", use_amp: bool = True
    ) -> pd.DataFrame:
        """Run end-to-end hybrid inference on a batch of [B, 3, 256, 256] images."""
        infer = HybridAEInference(
            real_pixel_ae=self.real_pixel_ae,
            ai_pixel_ae=self.ai_pixel_ae,
            real_feature_ae=self.real_feature_ae,
            ai_feature_ae=self.ai_feature_ae,
            extractor=self.extractor,
            device=device if device != "auto" else str(self.extractor.device),
            epsilon=self.epsilon,
            use_amp=use_amp,
        )
        pix_out = infer.pixel_infer.score_batch(images, return_residuals=False)
        feats = self.extractor.extract(images)
        feat_out = infer.feature_infer.score_features(feats)

        df = pd.DataFrame({
            "error_pixel_real": pix_out["error_real"].numpy(),
            "error_pixel_ai": pix_out["error_ai"].numpy(),
            "score_pixel": pix_out["score"].numpy(),
            "error_feature_real": feat_out["error_feature_real"].numpy(),
            "error_feature_ai": feat_out["error_feature_ai"].numpy(),
            "score_feature": feat_out["score_feature"].numpy(),
        })
        probs = self.fusion_classifier.predict_proba(df)
        df["score_hybrid"] = probs
        df["prediction"] = (probs >= self.threshold).astype(int)
        return df

    @torch.no_grad()
    def score_loader(
        self,
        loader: Any,
        default_split: str = "validation",
        use_amp: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Score an entire DataLoader using the bundled Hybrid detector."""
        infer = HybridAEInference(
            real_pixel_ae=self.real_pixel_ae,
            ai_pixel_ae=self.ai_pixel_ae,
            real_feature_ae=self.real_feature_ae,
            ai_feature_ae=self.ai_feature_ae,
            extractor=self.extractor,
            device=str(self.extractor.device),
            epsilon=self.epsilon,
            use_amp=use_amp,
        )
        df, perf = infer.score_loader(loader, default_split=default_split)
        probs = self.fusion_classifier.predict_proba(df)
        df["score_hybrid"] = probs
        df["prediction"] = (probs >= self.threshold).astype(int)
        return df, perf
