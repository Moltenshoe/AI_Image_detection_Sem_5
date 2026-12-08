"""Phase 3 controlled benchmark driver (temporary; removed after reporting).

Times internal phases of run_forensic_experiment via call-boundary wrappers and
samples hardware resources. Does not modify any training logic or config.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from unittest import mock

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "src"))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from src.experiments.registry import build_default_registry  # noqa: E402

BENCH_ROOT = "outputs/benchmark_phase3"
FEATURE_CACHE = "outputs/feature_cache"  # shared corrected cache (read + additive PCA files only)

EXPERIMENTS = [
    ("forensic_logreg_default_b111_pca83_r256_f100", "cpu"),
    ("forensic_xgb_default_b111_pca83_r256_f100", "cpu"),
    ("forensic_mlp_small_b111_r256_f100", "cuda"),
]

TIMINGS: dict = defaultdict(float)
COUNTS: dict = defaultdict(int)


class ResourceSampler(threading.Thread):
    def __init__(self, use_gpu: bool):
        super().__init__(daemon=True)
        self.use_gpu = use_gpu
        self.stop_evt = threading.Event()
        self.peak_rss_mb = 0.0
        self.min_avail_ram_mb = float("inf")
        self.cpu_samples = []
        self.gpu_util_samples = []
        self.gpu_mem_used_samples = []
        self.proc = psutil.Process(os.getpid())

    def run(self):
        while not self.stop_evt.is_set():
            rss = self.proc.memory_info().rss / 1e6
            avail = psutil.virtual_memory().available / 1e6
            self.peak_rss_mb = max(self.peak_rss_mb, rss)
            self.min_avail_ram_mb = min(self.min_avail_ram_mb, avail)
            self.cpu_samples.append(psutil.cpu_percent(interval=None))
            if self.use_gpu:
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                         "--format=csv,noheader,nounits"],
                        text=True, timeout=2,
                    ).strip().splitlines()[0]
                    util, mem = [float(v) for v in out.split(",")[:2]]
                    self.gpu_util_samples.append(util)
                    self.gpu_mem_used_samples.append(mem)
                except Exception:
                    pass
            self.stop_evt.wait(0.5)

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=3)


def make_timer():
    def timer(key):
        def deco(fn):
            def wrapper(*a, **k):
                t0 = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    TIMINGS[key] += time.perf_counter() - t0
                    COUNTS[key] += 1
            return wrapper
        return deco
    return timer


def run_one(exp_id: str, device: str) -> dict:
    from src.forensics import train_run as tr
    from src.training import feature_pca as fp
    from src.training import trainer as tmod
    from src.training import models as tmodels
    from src.evaluation.evaluator import ModelEvaluator

    reg = build_default_registry()
    cfg = reg.get(exp_id)
    out_dir = os.path.join(BENCH_ROOT, exp_id)
    if os.path.exists(out_dir):
        raise SystemExit(f"COLLISION: {out_dir} already exists; refusing to overwrite.")
    cfg.output_dir = out_dir
    cfg.checkpoint_dir = os.path.join(out_dir, "checkpoints")

    TIMINGS.clear()
    COUNTS.clear()
    is_cuda = device == "cuda" and tmod.resolve_device("cuda") == "cuda"
    import torch

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    sampler = ResourceSampler(use_gpu=is_cuda)

    timer = make_timer()
    patches = [
        mock.patch.object(tr, "_load_train_candidate_split", timer("load_train")(tr._load_train_candidate_split)),
        mock.patch.object(tr, "_load_canonical_validation_all111", timer("load_val")(tr._load_canonical_validation_all111)),
        mock.patch.object(tr, "load_transformed_split", timer("pca_cache_load")(tr.load_transformed_split)),
        mock.patch.object(tr, "save_transformed_split", timer("pca_cache_save")(tr.save_transformed_split)),
        mock.patch.object(fp, "fit_pca_transformer", timer("pca_fit")(fp.fit_pca_transformer)),
        mock.patch.object(fp.PCATransformer, "load", timer("pca_cache_load")(fp.PCATransformer.load)),
        mock.patch.object(fp.PCATransformer, "transform", timer("pca_transform")(fp.PCATransformer.transform)),
        mock.patch.object(tmod.TabularForensicTrainer, "fit", timer("model_fit")(tmod.TabularForensicTrainer.fit)),
        mock.patch.object(tmod.PyTorchTrainer, "fit", timer("model_fit")(tmod.PyTorchTrainer.fit)),
        mock.patch.object(tmod, "_atomic_torch_save", timer("checkpoint_save")(tmod._atomic_torch_save)),
        mock.patch.object(tmodels.XGBoostClassifierWrapper, "predict_proba", timer("val_inference")(tmodels.XGBoostClassifierWrapper.predict_proba)),
        mock.patch.object(tmodels.LogisticRegressionWrapper, "predict_proba", timer("val_inference")(tmodels.LogisticRegressionWrapper.predict_proba)),
        mock.patch.object(tmodels.CatBoostClassifierWrapper, "predict_proba", timer("val_inference")(tmodels.CatBoostClassifierWrapper.predict_proba)),
        mock.patch.object(ModelEvaluator, "evaluate_validation", timer("metrics_reporting")(ModelEvaluator.evaluate_validation)),
    ]
    if is_cuda:
        patches.append(mock.patch.object(tmodels.TinyMLP, "forward", timer("val_inference")(tmodels.TinyMLP.forward)))

    sampler.start()
    t0 = time.perf_counter()
    with patches[0]:
        for p in patches[1:]:
            p.start()
        try:
            res = tr.run_forensic_experiment(
                cfg, resume=False, device=device, threads=4,
                feature_cache_dir=FEATURE_CACHE,
            )
        finally:
            for p in reversed(patches[1:]):
                p.stop()
    total = time.perf_counter() - t0
    sampler.stop()

    out = {
        "experiment_id": exp_id,
        "device_requested": device,
        "status": res.get("status"),
        "total_wall_clock_sec": round(total, 3),
        "phase_timings_sec": {k: round(v, 3) for k, v in sorted(TIMINGS.items())},
        "phase_call_counts": dict(COUNTS),
        "peak_rss_mb": round(sampler.peak_rss_mb, 1),
        "min_available_ram_mb": round(sampler.min_avail_ram_mb, 1),
        "cpu_util_percent_avg": round(float(np.mean(sampler.cpu_samples)), 1) if sampler.cpu_samples else None,
        "cpu_util_percent_max": round(float(np.max(sampler.cpu_samples)), 1) if sampler.cpu_samples else None,
    }
    if is_cuda:
        out["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        out["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1e6, 1)
        out["gpu_util_percent_avg"] = round(float(np.mean(sampler.gpu_util_samples)), 1) if sampler.gpu_util_samples else None
        out["gpu_util_percent_max"] = round(float(np.max(sampler.gpu_util_samples)), 1) if sampler.gpu_util_samples else None
        out["gpu_mem_used_mb_max"] = round(float(np.max(sampler.gpu_mem_used_samples)), 1) if sampler.gpu_mem_used_samples else None
    else:
        out["device_actual"] = "cpu"
    return out


def main():
    os.makedirs(BENCH_ROOT, exist_ok=True)
    summary = []
    for exp_id, device in EXPERIMENTS:
        print(f"=== {exp_id} (device={device})", flush=True)
        rec = run_one(exp_id, device)
        summary.append(rec)
        with open(os.path.join(BENCH_ROOT, "benchmark_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()