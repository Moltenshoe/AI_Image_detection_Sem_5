"""Block 4 — Complete Hardware Efficiency Benchmarking for Hybrid AE v2 (Part E).

Measures model parameters, actual serialized checkpoint sizes, MACs/FLOPs,
end-to-end latency (mean, median, throughput), CUDA memory (baseline, peak,
delta allocated & reserved), and CPU bs=1 inference.

Can be invoked via CLI per (backbone, batch_size, device) in a fresh subprocess
to eliminate PyTorch CUDA caching-allocator contamination across runs.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import resource
import statistics
import tempfile
import time
from typing import Any, Callable, Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .feature_extractor import MobileNetV3FeatureExtractor
from .feature_model import FeatureAEConfig, FeatureAutoencoder
from .feature_trainer import FeatureAETrainer, FeatureTrainConfig
from .fusion import FusionClassifier
from .inference import (
    HybridDetectorBundle,
    compute_decision_score,
    compute_per_feature_mse,
    compute_per_image_mse,
)
from .model import ConvolutionalAutoencoder
from .trainer import AETrainConfig, AETrainer, resolve_device


def measure_macs_and_flops(
    module: nn.Module,
    sample_input: torch.Tensor,
) -> Dict[str, Any]:
    """Count Conv2d and Linear MACs and FLOPs (FLOPs = 2 * MACs) via forward hooks."""
    total_macs = 0
    hooks = []

    def _conv_hook(mod: nn.Conv2d, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        total_macs += b * c_out * h_out * w_out * (c_in_per_group * k_h * k_w)

    def _linear_hook(mod: nn.Linear, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        b = out.shape[0] if out.ndim >= 2 else 1
        total_macs += b * mod.in_features * mod.out_features

    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))

    was_training = module.training
    module.eval()
    with torch.no_grad():
        _ = module(sample_input)
    for h in hooks:
        h.remove()
    if was_training:
        module.train()

    return {
        "macs": int(total_macs),
        "flops": int(2 * total_macs),
        "convention": (
            "Conv2d + Linear only; 1 MAC = 1 multiply-accumulate, FLOPs = 2 * MACs. "
            "Excludes elementwise activations, norms, pooling, and bilinear upsampling."
        ),
    }


def _build_dummy_fitted_fusion(seed: int = 42) -> Tuple[FusionClassifier, int]:
    """Fit a minimal LogisticRegression FusionClassifier to measure exact params/size."""
    df = pd.DataFrame({
        "error_pixel_real": [0.01, 0.02, 0.20, 0.25],
        "error_pixel_ai": [0.20, 0.25, 0.01, 0.02],
        "score_pixel": [-2.9, -2.5, 2.9, 2.5],
        "error_feature_real": [0.01, 0.02, 0.20, 0.25],
        "error_feature_ai": [0.20, 0.25, 0.01, 0.02],
        "score_feature": [-2.9, -2.5, 2.9, 2.5],
        "label_a": [0, 0, 1, 1],
    })
    clf = FusionClassifier(model_type="logistic", feature_subset="all_6", seed=seed).fit(df)
    est = clf.estimator
    n_params = int(est.coef_.size + est.intercept_.size)
    return clf, n_params


def _file_size_mb(path: str) -> float:
    return round(os.path.getsize(path) / (1024 ** 2), 4)


def _state_dict_size_mb(module: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return round(buf.tell() / (1024 ** 2), 4)


def _get_cpu_model_name() -> str:
    """Read human-readable CPU model name from /proc/cpuinfo when available."""
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _time_callable(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 10,
    iters: int = 100,
    reps: int = 3,
    batch_size: int = 1,
) -> Dict[str, float]:
    for _ in range(warmup):
        _ = fn()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device) / (1024 ** 2)
        base_res = torch.cuda.memory_reserved(device) / (1024 ** 2)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        base_alloc = 0.0
        base_res = 0.0

    all_latencies_ms: List[float] = []
    rep_means_ms: List[float] = []
    for _ in range(reps):
        rep_lat: List[float] = []
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = (time.perf_counter() - t0) * 1000.0
            rep_lat.append(dt)
            all_latencies_ms.append(dt)
        rep_means_ms.append(statistics.mean(rep_lat))

    mean_batch_ms = float(statistics.mean(all_latencies_ms))
    median_batch_ms = float(statistics.median(all_latencies_ms))
    std_batch_ms = float(statistics.stdev(all_latencies_ms)) if len(all_latencies_ms) > 1 else 0.0
    rep_std_ms = float(statistics.stdev(rep_means_ms)) if len(rep_means_ms) > 1 else 0.0
    mean_img_ms = mean_batch_ms / batch_size
    median_img_ms = median_batch_ms / batch_size
    std_img_ms = std_batch_ms / batch_size

    if device.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    else:
        peak_alloc = 0.0
        peak_res = 0.0

    cpu_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    return {
        "reps": reps,
        "iters_per_rep": iters,
        "mean_batch_ms": round(mean_batch_ms, 3),
        "median_batch_ms": round(median_batch_ms, 3),
        "std_batch_ms": round(std_batch_ms, 3),
        "rep_mean_std_ms": round(rep_std_ms, 3),
        "mean_per_image_ms": round(mean_img_ms, 3),
        "median_per_image_ms": round(median_img_ms, 3),
        "std_per_image_ms": round(std_img_ms, 3),
        "throughput_img_per_sec": round(1000.0 / max(mean_img_ms, 1e-9), 2),
        "baseline_gpu_alloc_mb": round(base_alloc, 2),
        "peak_gpu_alloc_mb": round(peak_alloc, 2),
        "delta_gpu_alloc_mb": round(max(0.0, peak_alloc - base_alloc), 2),
        "baseline_gpu_reserved_mb": round(base_res, 2),
        "peak_gpu_reserved_mb": round(peak_res, 2),
        "delta_gpu_reserved_mb": round(max(0.0, peak_res - base_res), 2),
        "cpu_max_rss_mb": round(cpu_rss_mb, 2),
    }


def benchmark_backbone_and_hybrid(
    backbone_name: Literal["mobilenet_v3_large", "mobilenet_v3_small"] = "mobilenet_v3_large",
    batch_sizes: Tuple[int, ...] = (1, 4, 8),
    device: str = "auto",
    warmup: int = 10,
    iters: int = 100,
    reps: int = 3,
) -> Dict[str, Any]:
    """Run complete model-characteristic, checkpoint-size, MAC/FLOP, latency, and memory benchmarks."""
    dev = resolve_device(device)
    use_amp = dev.type == "cuda"

    extractor = MobileNetV3FeatureExtractor(
        backbone_name=backbone_name, device=str(dev), use_amp=use_amp
    )
    feat_dim = extractor.feature_dim

    real_pix = ConvolutionalAutoencoder().to(dev).eval()
    ai_pix = ConvolutionalAutoencoder().to(dev).eval()
    real_feat = FeatureAutoencoder(FeatureAEConfig(input_dim=feat_dim)).to(dev).eval()
    ai_feat = FeatureAutoencoder(FeatureAEConfig(input_dim=feat_dim)).to(dev).eval()
    fusion_clf, fusion_params = _build_dummy_fitted_fusion()

    ext_total, ext_trainable = extractor.count_parameters()
    pix_total = sum(p.numel() for p in real_pix.parameters())
    feat_ae_total = sum(p.numel() for p in real_feat.parameters())

    # E1: Complete parameter counts
    param_counts = {
        "extractor_total": ext_total,
        "extractor_trainable": ext_trainable,
        "single_pixel_ae": pix_total,
        "single_feature_ae": feat_ae_total,
        "fusion_classifier": fusion_params,
        "complete_pixel_detector": 2 * pix_total,
        "complete_feature_detector_total": ext_total + 2 * feat_ae_total,
        "complete_feature_detector_trainable": ext_trainable + 2 * feat_ae_total,
        "complete_hybrid_detector_total": ext_total + 2 * pix_total + 2 * feat_ae_total + fusion_params,
        "complete_hybrid_detector_frozen": ext_total,
        "complete_hybrid_detector_trainable": 2 * pix_total + 2 * feat_ae_total + fusion_params,
    }

    # E2: Actual serialized file sizes
    with tempfile.TemporaryDirectory() as tmpdir:
        pix_trainer = AETrainer(
            real_pix, "real", AETrainConfig(device=str(dev), use_amp=use_amp)
        )
        pix_ckpt_path = os.path.join(tmpdir, "pixel_ae_train.pt")
        pix_trainer.save_checkpoint(pix_ckpt_path, epoch=1)

        feat_trainer = FeatureAETrainer(
            real_feat, "real", FeatureTrainConfig(device=str(dev)),
            extractor_config=extractor.config,
        )
        feat_ckpt_path = os.path.join(tmpdir, "feature_ae_train.pt")
        feat_trainer.save_checkpoint(feat_ckpt_path, epoch=1)

        fus_path = os.path.join(tmpdir, "fusion.pkl")
        fusion_clf.save(fus_path)

        bundle = HybridDetectorBundle(
            real_pixel_ae=real_pix,
            ai_pixel_ae=ai_pix,
            real_feature_ae=real_feat,
            ai_feature_ae=ai_feat,
            extractor=extractor,
            fusion_classifier=fusion_clf,
            threshold=0.5,
        )
        bundle_path = os.path.join(tmpdir, "hybrid_bundle.pt")
        bundle.save(bundle_path)

        storage_sizes_mb = {
            "extractor_state_mb": _state_dict_size_mb(extractor),
            "single_pixel_ae_state_mb": _state_dict_size_mb(real_pix),
            "single_pixel_ae_training_ckpt_mb": _file_size_mb(pix_ckpt_path),
            "single_feature_ae_state_mb": _state_dict_size_mb(real_feat),
            "single_feature_ae_training_ckpt_mb": _file_size_mb(feat_ckpt_path),
            "fusion_classifier_pkl_mb": _file_size_mb(fus_path),
            "complete_hybrid_inference_bundle_mb": _file_size_mb(bundle_path),
        }

    # E3: Complete MACs and FLOPs per image (256x256 input -> 224x224 for MobileNetV3)
    x_1 = torch.rand(1, 3, 256, 256, device=dev)
    x_prep_1 = extractor.preprocess(x_1)
    f_1 = extractor.extract(x_1)

    ext_macs = measure_macs_and_flops(extractor.features, x_prep_1)
    pix_macs = measure_macs_and_flops(real_pix, x_1)
    feat_ae_macs = measure_macs_and_flops(real_feat, f_1)
    fusion_macs = fusion_params  # 6-feature linear dot product + bias

    macs_and_flops = {
        "input_resolution_pixel_ae": [1, 3, 256, 256],
        "input_resolution_backbone": list(x_prep_1.shape),
        "extractor_macs": ext_macs["macs"],
        "extractor_flops": ext_macs["flops"],
        "single_pixel_ae_macs": pix_macs["macs"],
        "single_pixel_ae_flops": pix_macs["flops"],
        "single_feature_ae_macs": feat_ae_macs["macs"],
        "single_feature_ae_flops": feat_ae_macs["flops"],
        "complete_pixel_detector_macs": 2 * pix_macs["macs"],
        "complete_pixel_detector_flops": 2 * pix_macs["flops"],
        "complete_feature_detector_macs": ext_macs["macs"] + 2 * feat_ae_macs["macs"],
        "complete_feature_detector_flops": ext_macs["flops"] + 2 * feat_ae_macs["flops"],
        "complete_hybrid_detector_macs": (
            ext_macs["macs"] + 2 * pix_macs["macs"] + 2 * feat_ae_macs["macs"] + fusion_macs
        ),
        "complete_hybrid_detector_flops": (
            ext_macs["flops"] + 2 * pix_macs["flops"] + 2 * feat_ae_macs["flops"] + 2 * fusion_macs
        ),
        "convention": ext_macs["convention"],
    }

    # E4 & E5: Component & End-to-End Runtime + Memory Benchmarks
    batch_results: Dict[str, Any] = {}
    for bs in batch_sizes:
        x_b = torch.rand(bs, 3, 256, 256, device=dev)
        f_b = extractor.extract(x_b)

        def _run_extract():
            return extractor.extract(x_b)

        def _run_feat_ae():
            with torch.no_grad():
                return real_feat(f_b), ai_feat(f_b)

        def _run_feat_branch():
            with torch.no_grad():
                f = extractor.extract(x_b)
                fr = real_feat(f)
                fa = ai_feat(f)
                efr = compute_per_feature_mse(f, fr)
                efa = compute_per_feature_mse(f, fa)
                sf = compute_decision_score(efr, efa)
                return efr, efa, sf

        def _run_pixel_branch():
            with torch.no_grad(), torch.amp.autocast(
                device_type=dev.type, enabled=use_amp
            ):
                pr = real_pix(x_b)
                pa = ai_pix(x_b)
            xf = x_b.float()
            epr = compute_per_image_mse(xf, pr.float())
            epa = compute_per_image_mse(xf, pa.float())
            sp = compute_decision_score(epr, epa)
            return epr, epa, sp

        def _run_hybrid_e2e():
            with torch.no_grad(), torch.amp.autocast(
                device_type=dev.type, enabled=use_amp
            ):
                pr = real_pix(x_b)
                pa = ai_pix(x_b)
                f = extractor.extract(x_b)
                fr = real_feat(f)
                fa = ai_feat(f)
            xf = x_b.float()
            epr = compute_per_image_mse(xf, pr.float())
            epa = compute_per_image_mse(xf, pa.float())
            sp = compute_decision_score(epr, epa)
            efr = compute_per_feature_mse(f, fr)
            efa = compute_per_feature_mse(f, fa)
            sf = compute_decision_score(efr, efa)
            df = pd.DataFrame({
                "error_pixel_real": epr.cpu().numpy(),
                "error_pixel_ai": epa.cpu().numpy(),
                "score_pixel": sp.cpu().numpy(),
                "error_feature_real": efr.cpu().numpy(),
                "error_feature_ai": efa.cpu().numpy(),
                "score_feature": sf.cpu().numpy(),
            })
            return fusion_clf.predict_proba(df)

        batch_results[f"bs_{bs}"] = {
            "feature_extraction": _time_callable(_run_extract, dev, warmup, iters, reps, bs),
            "feature_ae_only": _time_callable(_run_feat_ae, dev, warmup, iters, reps, bs),
            "complete_feature_branch": _time_callable(_run_feat_branch, dev, warmup, iters, reps, bs),
            "pixel_branch": _time_callable(_run_pixel_branch, dev, warmup, iters, reps, bs),
            "hybrid_end_to_end": _time_callable(_run_hybrid_e2e, dev, warmup, iters, reps, bs),
        }

    return {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "cpu_processor": _get_cpu_model_name(),
        "torch_num_threads": torch.get_num_threads(),
        "amp_enabled": use_amp,
        "precision": "amp_fp16_with_fp32_errors" if use_amp else "float32",
        "backbone_name": backbone_name,
        "weights_id": extractor.config.weights_id,
        "feature_dim": feat_dim,
        "parameter_counts": param_counts,
        "storage_sizes_mb": storage_sizes_mb,
        "macs_and_flops": macs_and_flops,
        "batch_benchmarks": batch_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hybrid AE v2 Efficiency")
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v3_large", "mobilenet_v3_small"],
        default="mobilenet_v3_large",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    res = benchmark_backbone_and_hybrid(
        backbone_name=args.backbone,
        batch_sizes=tuple(args.batch_sizes),
        device=args.device,
        warmup=args.warmup,
        iters=args.iters,
        reps=args.reps,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
