"""Independent One-Click Multi-Experiment Training Runner for the Autoencoder (AE) Pipeline.

Executes the 5 registered AE / Hybrid AE v2 experiments sequentially:
  1. ae_pixel_only       (Dual Pixel CAE: independent Real AE + AI AE)
  2. ae_feature_small    (Dual Feature AE on frozen MobileNetV3-Small)
  3. ae_feature_large    (Dual Feature AE on frozen MobileNetV3-Large)
  4. hybrid_ae_v2_small  (Pixel + Feature + Validation-Calibrated Fusion, Small)
  5. hybrid_ae_v2_large  (Pixel + Feature + Validation-Calibrated Fusion, Large)

Preserves:
- Completely independent Real and AI autoencoders (separate weights, optimizers, schedulers, checkpoints)
- Three-way disjoint validation partition (3,600 ae_val / 2,700 fusion_cal / 2,700 threshold_sel)
- Zero automatic test-set evaluation during training
- Atomic checkpointing, resume verification, RAM/VRAM/CPU safeguards, and standardized predictions
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, "4")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.ae.dataset import AEDictAdapter
from src.data.parquet_rows import group_shuffled_sampler
from src.ae.evaluation import compute_class_error_stats, select_validation_threshold
from src.ae.feature_dataset import (
    InMemoryFeatureDataset,
    extract_features_from_dataset,
)
from src.ae.feature_extractor import FeatureExtractorConfig, MobileNetV3FeatureExtractor
from src.ae.feature_model import FeatureAEConfig, FeatureAutoencoder
from src.ae.feature_trainer import (
    FeatureAETrainer,
    FeatureTrainConfig,
    load_feature_ae_from_checkpoint,
)
from src.ae.fusion import FusionClassifier, split_validation_three_way
from src.ae.inference import (
    DualAEInference,
    FeatureDualAEInference,
    HybridAEInference,
    HybridDetectorBundle,
)
from src.ae.model import CAEConfig, ConvolutionalAutoencoder
from src.ae.trainer import (
    AETrainConfig,
    AETrainer,
    load_ae_from_checkpoint,
    resolve_device,
    set_seed,
)
from src.data.split_dataset import SplitImageDataset
from src.data.deduplicated_manifest import DATASET_VERSION, manifest_dir
from src.evaluation.analysis import analyze_by_generator, analyze_errors, analyze_real_vs_ai
from src.evaluation.metrics import compute_binary_metrics
from src.experiments.config import ExperimentConfig
from src.experiments.registry import ExperimentRegistry, build_default_registry
from src.training.resource_safety import (
    PREDICTION_COLUMNS,
    MemoryGuard,
    ResourceLimitError,
    ResourceSafetyPolicy,
    atomic_write_json,
    atomic_write_parquet,
    check_disk_space,
    check_local_torchvision_weights,
    check_python_dependencies,
    check_writable_dir,
    configure_cpu_threads,
    resolve_repo_path,
    validate_prediction_dataframe,
)

# ==============================================================================
# USER CONFIGURATION (VS Code "Run Python File" One-Click Defaults)
# ==============================================================================
RUN_MODE: str = "all"  # Options: "all", "selected"
SELECTED_EXPERIMENT_IDS: Optional[List[str]] = None  # Used when RUN_MODE == "selected"
RESUME_BY_DEFAULT: bool = True  # Safely skip verified completed runs & resume incomplete
OVERWRITE_COMPLETED: bool = False  # Never overwrite completed runs unless explicitly True

DEVICE: str = "auto"  # "auto" selects CUDA when available, else CPU
USE_AMP: bool = True  # Mixed precision on CUDA for 4 GB VRAM safety
PIXEL_BATCH_SIZE: int = 8  # Conservative batch size for 256x256 Pixel CAE on 4 GB VRAM
MAX_PIXEL_BATCH_SIZE: int = 16
FEATURE_BATCH_SIZE: int = 64  # Batch size for compact 1D Feature AE
MAX_FEATURE_BATCH_SIZE: int = 128
NUM_WORKERS: int = 2  # Bounded DataLoader workers (0 or 2)
MAX_CPU_THREADS: int = 4

MIN_AVAILABLE_RAM_GB: float = 4.0
MAX_PROCESS_RAM_GB: float = 8.0
MAX_VRAM_FRACTION: float = 0.88
MIN_FREE_DISK_GB: float = 2.0

OUTPUT_ROOT: str = "outputs/experiments"
FEATURE_CACHE_DIR: str = "outputs/ae_feature_cache"
# ==============================================================================

REQUIRED_AE_PACKAGES: Tuple[str, ...] = (
    "torch",
    "torchvision",
    "cv2",
    "PIL",
    "numpy",
    "pandas",
    "pyarrow",
    "sklearn",
    "psutil",
)


def _setup_logger(log_path: str, experiment_id: str) -> logging.Logger:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    logger = logging.getLogger(f"ae.train_run.{experiment_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        h.flush()
        h.close()
        logger.removeHandler(h)


def _make_model_progress_logger(logger: logging.Logger, experiment_id: str, model_name: str) -> Any:
    def _log_epoch(event: Dict[str, Any]) -> None:
        resources = event.get("resources", {})
        logger.info(
            "stage=train config=%s model=%s epoch=%d/%d train_loss=%.7f val_loss=%.7f lr=%.3g "
            "best_epoch=%d early_stop_wait=%d/%d elapsed_epoch=%.1fs eta=%.1fh samples=%d "
            "RSS=%.0fMB RAM_available=%.0fMB VRAM=%.0f/%.0fMB best_ckpt=%s",
            experiment_id, model_name, event["epoch_number"], event["total_epochs"],
            event["train_loss"], event["val_loss"], event["lr"], event["best_epoch"],
            event["epochs_without_improvement"], event["early_stopping_patience"],
            event.get("epoch_seconds", 0.0), event["estimated_remaining_sec"] / 3600.0,
            event.get("samples_seen", 0), resources.get("process_rss_mb", 0.0),
            resources.get("sys_available_ram_mb", 0.0), resources.get("cuda_allocated_mb", 0.0),
            resources.get("cuda_total_vram_mb", 0.0), event["best_checkpoint_saved"],
        )
        for handler in logger.handlers:
            handler.flush()
    return _log_epoch


def _make_bounded_loader(
    dataset: Any,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    nw = max(0, min(int(num_workers), 2))
    sampler = group_shuffled_sampler(dataset) if shuffle else None
    generator = None
    if shuffle and sampler is None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle and sampler is None),
        "num_workers": nw,
        "pin_memory": pin_memory,
        "drop_last": False,
        "generator": generator,
    }
    if sampler is not None:
        kwargs["sampler"] = sampler
    if nw > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def preflight_ae(
    configs: Sequence[ExperimentConfig],
    output_root: str = OUTPUT_ROOT,
    feature_cache_dir: str = FEATURE_CACHE_DIR,
    device: str = DEVICE,
    policy: Optional[ResourceSafetyPolicy] = None,
) -> Dict[str, Any]:
    """Verify dependencies, datasets, local pretrained weights, disk space, permissions, and RAM."""
    pol = policy or ResourceSafetyPolicy(
        min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
        max_process_ram_gb=MAX_PROCESS_RAM_GB,
        max_vram_fraction=MAX_VRAM_FRACTION,
        min_free_disk_gb=MIN_FREE_DISK_GB,
        max_cpu_threads=MAX_CPU_THREADS,
    )
    versions = check_python_dependencies(REQUIRED_AE_PACKAGES)

    proc_train_dir = resolve_repo_path("data/processed/train")
    raw_dir = resolve_repo_path("data/defactify/data")
    out_dir = resolve_repo_path(output_root)
    cache_dir = resolve_repo_path(feature_cache_dir)

    if not os.path.isfile(os.path.join(proc_train_dir, "manifest.json")):
        raise FileNotFoundError(f"Missing processed train manifest in: {proc_train_dir}")
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Missing raw Defactify data directory: {raw_dir}")

    # Check local pretrained weights for any feature/hybrid experiment
    needed_backbones: List[str] = []
    for cfg in configs:
        ae_mode = cfg.feature_representation.get("ae_mode", "hybrid")
        if ae_mode in ("feature", "hybrid"):
            bb = cfg.feature_representation.get("backbone", "mobilenet_v3_large")
            if bb not in needed_backbones:
                needed_backbones.append(bb)
    local_weights = check_local_torchvision_weights(needed_backbones) if needed_backbones else {}

    free_gb = check_disk_space(out_dir, min_free_gb=pol.min_free_disk_gb)
    check_writable_dir(out_dir)
    check_writable_dir(cache_dir)

    resolved_dev = resolve_device(device)
    guard = MemoryGuard(pol)
    snap = guard.check_ram(stage="ae_preflight")
    if resolved_dev.type == "cuda":
        snap = guard.snapshot(device=resolved_dev)

    return {
        "pipeline": "ae",
        "device": str(resolved_dev),
        "cuda_available": torch.cuda.is_available(),
        "detected_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_threads": pol.max_cpu_threads,
        "free_disk_gb": free_gb,
        "local_weights": local_weights,
        "ram_vram": snap,
        "package_versions": versions,
    }


def _is_experiment_completed(
    exp_dir: str,
    expected_config: Optional[ExperimentConfig] = None,
) -> bool:
    meta_path = os.path.join(exp_dir, "experiment_metadata.json")
    if not os.path.isfile(meta_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return False
    if meta.get("status") != "completed":
        return False

    required = (
        os.path.join(exp_dir, "config.json"),
        os.path.join(exp_dir, "validation_results.json"),
        os.path.join(exp_dir, "validation_predictions.parquet"),
    )
    if not all(os.path.isfile(p) for p in required):
        return False

    if expected_config is not None:
        saved_cfg = ExperimentConfig.load(os.path.join(exp_dir, "config.json"))
        if saved_cfg.checkpoint_compatibility_key() != expected_config.checkpoint_compatibility_key():
            raise ValueError(
                f"Completed AE experiment at '{exp_dir}' has incompatible config "
                f"(saved={saved_cfg.checkpoint_compatibility_key()}, "
                f"expected={expected_config.checkpoint_compatibility_key()})."
            )
    return True


def _build_feature_subset_view(
    full_ds: InMemoryFeatureDataset,
    class_filter: Optional[str] = None,
    allowed_sample_idxs: Optional[Sequence[int]] = None,
) -> InMemoryFeatureDataset:
    return InMemoryFeatureDataset(
        features=full_ds.features,
        labels=full_ds.labels,
        sample_idxs=full_ds.sample_idxs,
        image_ids=full_ds.image_ids,
        split=full_ds.split,
        preprocessing_version=full_ds.preprocessing_version,
        backbone_name=full_ds.backbone_name,
        weights_id=full_ds.weights_id,
        feature_dim=full_ds.feature_dim,
        preprocessing_config=full_ds.preprocessing_config,
        extractor_version=full_ds.extractor_version,
        l2_normalize=full_ds.l2_normalize,
        class_filter=class_filter,
        allowed_sample_idxs=allowed_sample_idxs,
    )


def _enrich_and_validate_predictions(
    raw_df: pd.DataFrame,
    score_col: str,
    val_meta_lookup: Dict[int, Dict[str, Any]],
) -> pd.DataFrame:
    """Standardize AE validation predictions to PREDICTION_COLUMNS (AI=1, higher=AI)."""
    df = raw_df.copy()
    df["sample_idx"] = df["sample_idx"].astype(int)
    df["split"] = "validation"
    df["label_a"] = df["label_a"].astype(int)
    df["label_b"] = [int(val_meta_lookup.get(int(s), {}).get("label_b", -1)) for s in df["sample_idx"]]
    df["generator_name"] = [str(val_meta_lookup.get(int(s), {}).get("generator_name", "Unknown")) for s in df["sample_idx"]]
    df["raw_score"] = df[score_col].astype(np.float64)
    out = df[list(PREDICTION_COLUMNS)].sort_values("sample_idx").reset_index(drop=True)
    return validate_prediction_dataframe(out, expected_split="validation")


def _save_validation_outputs(
    exp_dir: str,
    cfg: ExperimentConfig,
    thr_pred_df: pd.DataFrame,
    full_pred_df: pd.DataFrame,
    thr_info: Dict[str, Any],
    val_parts: Dict[str, Tuple[int, ...]],
    raw_error_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    y_true = thr_pred_df["label_a"].to_numpy(dtype=np.int64)
    y_score = thr_pred_df["raw_score"].to_numpy(dtype=np.float64)
    frozen_thr = float(thr_info["threshold"])
    metrics = compute_binary_metrics(y_true, y_score, threshold=frozen_thr)

    eval_df = thr_pred_df.rename(columns={"raw_score": "score"})
    val_results = {
        "experiment_id": cfg.experiment_id,
        "pipeline": cfg.pipeline,
        "ae_mode": cfg.feature_representation.get("ae_mode"),
        "split": "validation",
        "validation_protocol": cfg.validation_protocol,
        "validation_partition_sizes": {k: len(v) for k, v in val_parts.items()},
        "frozen_threshold": frozen_thr,
        "threshold_selection": thr_info,
        "metrics": metrics,
        "real_vs_ai": analyze_real_vs_ai(eval_df, frozen_thr),
        "per_generator": analyze_by_generator(eval_df, frozen_thr),
        "error_analysis": analyze_errors(eval_df, frozen_thr),
        "ae_reconstruction_error_stats": compute_class_error_stats(raw_error_df) if raw_error_df is not None else None,
    }
    atomic_write_json(val_results, os.path.join(exp_dir, "validation_results.json"))
    val_pred_path = os.path.join(exp_dir, "validation_predictions.parquet")
    atomic_write_parquet(full_pred_df, val_pred_path)
    if raw_error_df is not None:
        error_path = os.path.join(exp_dir, "validation_reconstruction_errors.parquet")
        atomic_write_parquet(raw_error_df.sort_values("sample_idx").reset_index(drop=True), error_path)
        val_results["reconstruction_errors_path"] = error_path
        atomic_write_json(val_results, os.path.join(exp_dir, "validation_results.json"))
    return val_results


def _cap_dataset(ds: Any, max_samples: Optional[int]) -> Any:
    if max_samples is None or len(ds) <= max_samples:
        return ds
    return Subset(ds, list(range(int(max_samples))))


def run_ae_experiment(
    config: ExperimentConfig,
    resume: bool = False,
    overwrite: bool = False,
    device: str = DEVICE,
    num_workers: int = NUM_WORKERS,
    threads: int = MAX_CPU_THREADS,
    pixel_batch_size: int = PIXEL_BATCH_SIZE,
    feature_batch_size: int = FEATURE_BATCH_SIZE,
    feature_cache_dir: str = FEATURE_CACHE_DIR,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> Dict[str, Any]:
    """Execute a single AE / Hybrid AE v2 experiment sequentially (validation only, never test)."""
    configure_cpu_threads(threads)
    resolved_dev = resolve_device(device)
    guard = memory_guard or MemoryGuard(
        ResourceSafetyPolicy(
            min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
            max_process_ram_gb=MAX_PROCESS_RAM_GB,
            max_vram_fraction=MAX_VRAM_FRACTION,
            max_cpu_threads=threads,
        )
    )
    guard.check_ram(stage=f"before_{config.experiment_id}")
    guard.check_vram(resolved_dev, stage=f"before_{config.experiment_id}")

    cfg = ExperimentConfig.from_dict(config.to_dict())
    if manifest_dir() is None:
        raise RuntimeError("Set MINOR_DEDUP_MANIFEST_DIR to the verified deduplicated manifest before AE training.")
    cfg.dataset_version = DATASET_VERSION
    cfg.output_dir = resolve_repo_path(cfg.output_dir)
    cfg.checkpoint_dir = resolve_repo_path(cfg.checkpoint_dir)
    cache_dir_resolved = resolve_repo_path(feature_cache_dir)

    exp_dir = cfg.output_dir
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    meta_path = os.path.join(exp_dir, "experiment_metadata.json")
    log_path = os.path.join(exp_dir, "train.log")

    if _is_experiment_completed(exp_dir, expected_config=cfg) and not overwrite:
        if resume:
            return {
                "experiment_id": cfg.experiment_id,
                "status": "skipped_completed",
                "output_dir": exp_dir,
            }
        raise FileExistsError(
            f"Completed AE experiment already exists at '{exp_dir}'. "
            "Pass --resume to skip or --overwrite to re-run."
        )

    ae_mode = cfg.feature_representation.get("ae_mode", "hybrid")
    backbone_name = cfg.feature_representation.get("backbone", "mobilenet_v3_large")
    eff_pixel_bs = min(int(pixel_batch_size), MAX_PIXEL_BATCH_SIZE)
    eff_feat_bs = min(int(feature_batch_size), MAX_FEATURE_BATCH_SIZE)
    pin = resolved_dev.type == "cuda"
    use_amp = bool(USE_AMP and resolved_dev.type == "cuda")

    logger = _setup_logger(log_path, cfg.experiment_id)
    if resolved_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_dev)
    snap_start = guard.snapshot(device=resolved_dev)
    t0 = time.perf_counter()

    try:
        logger.info(
            "Starting AE '%s' | mode=%s | backbone=%s | pixel_bs=%d | feat_bs=%d | dev=%s | RSS=%.1fMB",
            cfg.experiment_id,
            ae_mode,
            backbone_name,
            eff_pixel_bs,
            eff_feat_bs,
            resolved_dev,
            snap_start["process_rss_mb"],
        )
        cfg.save(os.path.join(exp_dir, "config.json"))
        atomic_write_json(
            {
                "experiment_id": cfg.experiment_id,
                "status": "running",
                "ae_mode": ae_mode,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "device": str(resolved_dev),
                "actual_pixel_batch_size": eff_pixel_bs,
                "actual_feature_batch_size": eff_feat_bs,
                "num_workers": int(num_workers),
                "cpu_threads": int(threads),
                "snapshot_start": snap_start,
            },
            meta_path,
        )

        set_seed(cfg.seed)
        val_meta_ds = SplitImageDataset(split="validation", resolution=256)
        val_records = val_meta_ds.get_metadata_records()
        val_meta_lookup = {int(r["sample_idx"]): r for r in val_records}

        if max_val_samples is not None:
            sub_records = val_records[: int(max_val_samples)]
            val_parts = split_validation_three_way(
                labels=[int(r["label_a"]) for r in sub_records],
                sample_idxs=[int(r["sample_idx"]) for r in sub_records],
                seed=cfg.seed,
            )
            eval_allowed = [int(r["sample_idx"]) for r in sub_records]
        else:
            val_parts = split_validation_three_way(
                labels=[int(r["label_a"]) for r in val_records],
                sample_idxs=[int(r["sample_idx"]) for r in val_records],
                seed=cfg.seed,
            )
            eval_allowed = None

        p_cfg = AETrainConfig(
            batch_size=eff_pixel_bs,
            max_epochs=cfg.max_epochs,
            seed=cfg.seed,
            use_amp=use_amp,
            device=str(resolved_dev),
        )
        f_cfg = FeatureTrainConfig(
            batch_size=eff_feat_bs,
            max_epochs=cfg.max_epochs,
            seed=cfg.seed,
            device=str(resolved_dev),
        )

        # Helper to train/resume independent Real & AI Pixel AEs
        def _run_pixel_pair(sub_ckpt_dir: str) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
            m_cfg = CAEConfig()
            r_tr = _cap_dataset(AEDictAdapter(split="train", class_filter="real"), max_train_samples)
            r_va = AEDictAdapter(split="validation", class_filter="real", allowed_sample_idxs=val_parts["ae_val"])
            a_tr = _cap_dataset(AEDictAdapter(split="train", class_filter="ai"), max_train_samples)
            a_va = AEDictAdapter(split="validation", class_filter="ai", allowed_sample_idxs=val_parts["ae_val"])

            r_trainer = AETrainer(
                ConvolutionalAutoencoder(m_cfg), "real",
                train_config=p_cfg, checkpoint_dir=sub_ckpt_dir, memory_guard=guard,
                progress_callback=_make_model_progress_logger(logger, cfg.experiment_id, "pixel_real"),
            )
            r_last = os.path.join(sub_ckpt_dir, "real_ae_last.pt") if resume else None
            r_sum = r_trainer.fit(
                _make_bounded_loader(r_tr, eff_pixel_bs, True, num_workers, cfg.seed, pin),
                _make_bounded_loader(r_va, eff_pixel_bs, False, num_workers, cfg.seed, pin),
                resume_from=r_last,
            )
            del r_trainer
            MemoryGuard.release(resolved_dev)

            a_trainer = AETrainer(
                ConvolutionalAutoencoder(m_cfg), "ai",
                train_config=p_cfg, checkpoint_dir=sub_ckpt_dir, memory_guard=guard,
                progress_callback=_make_model_progress_logger(logger, cfg.experiment_id, "pixel_ai"),
            )
            a_last = os.path.join(sub_ckpt_dir, "ai_ae_last.pt") if resume else None
            a_sum = a_trainer.fit(
                _make_bounded_loader(a_tr, eff_pixel_bs, True, num_workers, cfg.seed, pin),
                _make_bounded_loader(a_va, eff_pixel_bs, False, num_workers, cfg.seed, pin),
                resume_from=a_last,
            )
            del a_trainer
            MemoryGuard.release(resolved_dev)
            return r_sum["best_checkpoint_path"], a_sum["best_checkpoint_path"], r_sum, a_sum

        # Helper to train/resume independent Real & AI Feature AEs
        def _run_feature_pair(sub_ckpt_dir: str) -> Tuple[str, str, FeatureExtractorConfig, Dict[str, Any], Dict[str, Any]]:
            ext_cfg = FeatureExtractorConfig(backbone_name=backbone_name)
            extractor = MobileNetV3FeatureExtractor(backbone_name=backbone_name, config=ext_cfg, device=str(resolved_dev), use_amp=use_amp)

            def _cpath(split: str) -> Optional[str]:
                if max_train_samples is not None or max_val_samples is not None:
                    return None
                namespace = cfg.dataset_version
                return os.path.join(
                    cache_dir_resolved,
                    namespace,
                    f"{split}_{ext_cfg.backbone_name}_{ext_cfg.extractor_version}.pt",
                )

            tr_ds_in = _cap_dataset(AEDictAdapter(split="train", class_filter=None), max_train_samples)
            va_ds_in = AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=eval_allowed)
            tr_feats = extract_features_from_dataset(tr_ds_in, extractor=extractor, batch_size=32, num_workers=num_workers, cache_path=_cpath("train"))
            va_feats = extract_features_from_dataset(va_ds_in, extractor=extractor, batch_size=32, num_workers=num_workers, cache_path=_cpath("validation"))

            fm_cfg = FeatureAEConfig(input_dim=extractor.feature_dim)
            r_tr = _build_feature_subset_view(tr_feats, class_filter="real")
            a_tr = _build_feature_subset_view(tr_feats, class_filter="ai")
            r_va = _build_feature_subset_view(va_feats, class_filter="real", allowed_sample_idxs=val_parts["ae_val"])
            a_va = _build_feature_subset_view(va_feats, class_filter="ai", allowed_sample_idxs=val_parts["ae_val"])

            r_trainer = FeatureAETrainer(
                FeatureAutoencoder(fm_cfg), "real",
                train_config=f_cfg, checkpoint_dir=sub_ckpt_dir, extractor_config=ext_cfg, memory_guard=guard,
                progress_callback=_make_model_progress_logger(logger, cfg.experiment_id, "feature_real"),
            )
            r_last = os.path.join(sub_ckpt_dir, "real_feature_ae_last.pt") if resume else None
            r_sum = r_trainer.fit(
                _make_bounded_loader(r_tr, eff_feat_bs, True, 0, cfg.seed, False),
                _make_bounded_loader(r_va, eff_feat_bs, False, 0, cfg.seed, False),
                resume_from=r_last,
            )
            del r_trainer
            MemoryGuard.release(resolved_dev)

            a_trainer = FeatureAETrainer(
                FeatureAutoencoder(fm_cfg), "ai",
                train_config=f_cfg, checkpoint_dir=sub_ckpt_dir, extractor_config=ext_cfg, memory_guard=guard,
                progress_callback=_make_model_progress_logger(logger, cfg.experiment_id, "feature_ai"),
            )
            a_last = os.path.join(sub_ckpt_dir, "ai_feature_ae_last.pt") if resume else None
            a_sum = a_trainer.fit(
                _make_bounded_loader(a_tr, eff_feat_bs, True, 0, cfg.seed, False),
                _make_bounded_loader(a_va, eff_feat_bs, False, 0, cfg.seed, False),
                resume_from=a_last,
            )
            del a_trainer, extractor, tr_feats, va_feats
            MemoryGuard.release(resolved_dev)
            return r_sum["best_checkpoint_path"], a_sum["best_checkpoint_path"], ext_cfg, r_sum, a_sum

        if ae_mode == "pixel":
            r_best, a_best, r_sum, a_sum = _run_pixel_pair(cfg.checkpoint_dir)
            real_ae, _ = load_ae_from_checkpoint(r_best, device=str(resolved_dev))
            ai_ae, _ = load_ae_from_checkpoint(a_best, device=str(resolved_dev))
            infer = DualAEInference(real_ae, ai_ae, device=str(resolved_dev), use_amp=use_amp)

            val_loader = _make_bounded_loader(
                AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=eval_allowed),
                eff_pixel_bs, False, num_workers, cfg.seed, pin,
            )
            val_raw = infer.score_loader(val_loader, default_split="validation")
            full_pred_df = _enrich_and_validate_predictions(val_raw, "score", val_meta_lookup)
            thr_raw = val_raw[val_raw["sample_idx"].isin(set(val_parts["threshold_sel"]))]
            thr_info = select_validation_threshold(thr_raw, criterion="balanced_accuracy", score_col="score")
            thr_pred_df = full_pred_df[full_pred_df["sample_idx"].isin(set(val_parts["threshold_sel"]))].reset_index(drop=True)
            val_results = _save_validation_outputs(exp_dir, cfg, thr_pred_df, full_pred_df, thr_info, val_parts, raw_error_df=val_raw)
            train_summaries = {"real": {k: v for k, v in r_sum.items() if k != "history"}, "ai": {k: v for k, v in a_sum.items() if k != "history"}}
            del real_ae, ai_ae, infer

        elif ae_mode == "feature":
            r_best, a_best, ext_cfg, r_sum, a_sum = _run_feature_pair(cfg.checkpoint_dir)
            extractor = MobileNetV3FeatureExtractor(backbone_name=backbone_name, config=ext_cfg, device=str(resolved_dev), use_amp=use_amp)
            real_fae, _ = load_feature_ae_from_checkpoint(r_best, device=str(resolved_dev))
            ai_fae, _ = load_feature_ae_from_checkpoint(a_best, device=str(resolved_dev))
            infer_f = FeatureDualAEInference(real_fae, ai_fae, extractor=extractor, device=str(resolved_dev))

            val_loader = _make_bounded_loader(
                AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=eval_allowed),
                eff_pixel_bs, False, num_workers, cfg.seed, pin,
            )
            val_raw, _ = infer_f.score_loader(val_loader, default_split="validation")
            full_pred_df = _enrich_and_validate_predictions(val_raw, "score_feature", val_meta_lookup)
            thr_raw = val_raw[val_raw["sample_idx"].isin(set(val_parts["threshold_sel"]))]
            thr_info = select_validation_threshold(thr_raw, criterion="balanced_accuracy", score_col="score_feature")
            thr_pred_df = full_pred_df[full_pred_df["sample_idx"].isin(set(val_parts["threshold_sel"]))].reset_index(drop=True)
            val_results = _save_validation_outputs(exp_dir, cfg, thr_pred_df, full_pred_df, thr_info, val_parts, raw_error_df=val_raw)
            train_summaries = {"real": {k: v for k, v in r_sum.items() if k != "history"}, "ai": {k: v for k, v in a_sum.items() if k != "history"}}
            del real_fae, ai_fae, extractor, infer_f

        else:  # hybrid
            pix_ckpt = os.path.join(cfg.checkpoint_dir, "pixel")
            feat_ckpt = os.path.join(cfg.checkpoint_dir, "feature")
            rp_best, ap_best, rp_sum, ap_sum = _run_pixel_pair(pix_ckpt)
            rf_best, af_best, ext_cfg, rf_sum, af_sum = _run_feature_pair(feat_ckpt)

            real_pix, _ = load_ae_from_checkpoint(rp_best, device=str(resolved_dev))
            ai_pix, _ = load_ae_from_checkpoint(ap_best, device=str(resolved_dev))
            real_feat, _ = load_feature_ae_from_checkpoint(rf_best, device=str(resolved_dev))
            ai_feat, _ = load_feature_ae_from_checkpoint(af_best, device=str(resolved_dev))
            extractor = MobileNetV3FeatureExtractor(backbone_name=backbone_name, config=ext_cfg, device=str(resolved_dev), use_amp=use_amp)

            hybrid_infer = HybridAEInference(
                real_pixel_ae=real_pix, ai_pixel_ae=ai_pix,
                real_feature_ae=real_feat, ai_feature_ae=ai_feat,
                extractor=extractor, device=str(resolved_dev), use_amp=use_amp,
            )
            cal_loader = _make_bounded_loader(
                AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=val_parts["fusion_cal"]),
                eff_pixel_bs, False, num_workers, cfg.seed, pin,
            )
            thr_loader = _make_bounded_loader(
                AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=val_parts["threshold_sel"]),
                eff_pixel_bs, False, num_workers, cfg.seed, pin,
            )
            ae_val_loader = _make_bounded_loader(
                AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=val_parts["ae_val"]),
                eff_pixel_bs, False, num_workers, cfg.seed, pin,
            )
            cal_df, _ = hybrid_infer.score_loader(cal_loader, default_split="validation")
            thr_df, _ = hybrid_infer.score_loader(thr_loader, default_split="validation")
            ae_val_df, _ = hybrid_infer.score_loader(ae_val_loader, default_split="validation")

            fusion_subset = cfg.feature_representation.get("fusion_subset", "all_6")
            fusion = FusionClassifier(model_type="logistic", feature_subset=fusion_subset, seed=cfg.seed)
            fusion.fit(cal_df)
            fusion.save(os.path.join(exp_dir, "fusion_classifier.pkl"))

            for sub_df in (cal_df, thr_df, ae_val_df):
                sub_df["score_hybrid"] = fusion.predict_proba(sub_df)

            thr_info = select_validation_threshold(thr_df, criterion="balanced_accuracy", score_col="score_hybrid")
            bundle = HybridDetectorBundle(
                real_pixel_ae=real_pix, ai_pixel_ae=ai_pix,
                real_feature_ae=real_feat, ai_feature_ae=ai_feat,
                extractor=extractor, fusion_classifier=fusion,
                threshold=float(thr_info["threshold"]),
                metadata={"validation_partition_sizes": {k: len(v) for k, v in val_parts.items()}, "seed": cfg.seed},
            )
            bundle.save(os.path.join(exp_dir, "hybrid_detector_bundle.pt"))

            full_raw = pd.concat([ae_val_df, cal_df, thr_df], ignore_index=True)
            full_pred_df = _enrich_and_validate_predictions(full_raw, "score_hybrid", val_meta_lookup)
            thr_pred_df = full_pred_df[full_pred_df["sample_idx"].isin(set(val_parts["threshold_sel"]))].reset_index(drop=True)
            val_results = _save_validation_outputs(exp_dir, cfg, thr_pred_df, full_pred_df, thr_info, val_parts, raw_error_df=full_raw)
            train_summaries = {
                "pixel_real": {k: v for k, v in rp_sum.items() if k != "history"},
                "pixel_ai": {k: v for k, v in ap_sum.items() if k != "history"},
                "feature_real": {k: v for k, v in rf_sum.items() if k != "history"},
                "feature_ai": {k: v for k, v in af_sum.items() if k != "history"},
            }
            del real_pix, ai_pix, real_feat, ai_feat, extractor, hybrid_infer

        snap_end = guard.snapshot(device=resolved_dev)
        elapsed = round(time.perf_counter() - t0, 3)

        final_meta = {
            "experiment_id": cfg.experiment_id,
            "status": "completed",
            "ae_mode": ae_mode,
            "backbone": backbone_name if ae_mode in ("feature", "hybrid") else None,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "duration_sec": elapsed,
            "device": str(resolved_dev),
            "actual_pixel_batch_size": eff_pixel_bs,
            "actual_feature_batch_size": eff_feat_bs,
            "num_workers": int(num_workers),
            "cpu_threads": int(threads),
            "val_samples_total": int(len(full_pred_df)),
            "threshold_sel_samples": int(len(thr_pred_df)),
            "frozen_threshold": float(val_results["frozen_threshold"]),
            "val_roc_auc": float(val_results["metrics"]["roc_auc"]),
            "val_pr_auc": float(val_results["metrics"]["pr_auc"]),
            "val_f1_score": float(val_results["metrics"]["f1_score"]),
            "snapshot_start": snap_start,
            "snapshot_end": snap_end,
            "train_summaries": train_summaries,
            "validation_predictions_path": os.path.join(exp_dir, "validation_predictions.parquet"),
        }
        atomic_write_json(final_meta, meta_path)
        logger.info(
            "Completed AE '%s' in %.2fs | val_roc_auc=%.4f | thr=%.4f | RSS=%.1fMB",
            cfg.experiment_id,
            elapsed,
            val_results["metrics"]["roc_auc"],
            val_results["frozen_threshold"],
            snap_end["process_rss_mb"],
        )
        return final_meta

    except Exception as exc:
        logger.exception("AE experiment '%s' failed: %s", cfg.experiment_id, exc)
        atomic_write_json(
            {
                "experiment_id": cfg.experiment_id,
                "status": "failed",
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "snapshot": guard.snapshot(device=resolved_dev),
            },
            meta_path,
        )
        raise

    finally:
        MemoryGuard.release(resolved_dev)
        _close_logger(logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-Click Safe AE / Hybrid AE v2 Training Runner.")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--experiment-id", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_COMPLETED)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--feature-cache-dir", type=str, default=FEATURE_CACHE_DIR)
    parser.add_argument("--threads", type=int, default=MAX_CPU_THREADS)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--pixel-batch-size", type=int, default=PIXEL_BATCH_SIZE)
    parser.add_argument("--feature-batch-size", type=int, default=FEATURE_BATCH_SIZE)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    reg = build_default_registry()
    ae_cfgs = reg.filter(group="ae_v2")

    if args.list:
        for cfg in ae_cfgs:
            print(
                f"{cfg.experiment_id}  [pipeline={cfg.pipeline} | arch={cfg.model_architecture} | "
                f"rep={cfg.feature_representation} | epochs={cfg.max_epochs}]"
            )
        print(f"Total registered AE experiments: {len(ae_cfgs)}")
        return

    resume = RESUME_BY_DEFAULT if (args.resume is None and not args.no_resume) else bool(args.resume)
    if args.experiment_id is not None:
        cfg = reg.get(args.experiment_id)
        if cfg.pipeline not in ("ae", "hybrid"):
            raise ValueError(f"Experiment '{args.experiment_id}' is not an AE/Hybrid experiment.")
        configs = [cfg]
    elif RUN_MODE == "selected" and SELECTED_EXPERIMENT_IDS and not args.all:
        configs = [reg.get(eid) for eid in SELECTED_EXPERIMENT_IDS]
    else:
        configs = ae_cfgs

    out_root = resolve_repo_path(args.output_dir)
    cache_dir = resolve_repo_path(args.feature_cache_dir)
    adjusted_configs: List[ExperimentConfig] = []
    for cfg in configs:
        c = ExperimentConfig.from_dict(cfg.to_dict())
        if manifest_dir() is None:
            raise RuntimeError("Set MINOR_DEDUP_MANIFEST_DIR to the verified deduplicated manifest before AE training.")
        c.dataset_version = DATASET_VERSION
        c.output_dir = os.path.join(out_root, c.experiment_id)
        c.checkpoint_dir = os.path.join(c.output_dir, "checkpoints")
        if args.max_epochs is not None:
            c.max_epochs = int(args.max_epochs)
        adjusted_configs.append(c)

    if args.dry_run:
        summary = [
            {
                "experiment_id": c.experiment_id,
                "ae_mode": c.feature_representation.get("ae_mode"),
                "backbone": c.feature_representation.get("backbone"),
                "pixel_batch_size": min(args.pixel_batch_size, MAX_PIXEL_BATCH_SIZE),
                "feature_batch_size": min(args.feature_batch_size, MAX_FEATURE_BATCH_SIZE),
                "max_epochs": c.max_epochs,
                "output_dir": c.output_dir,
            }
            for c in adjusted_configs
        ]
        print(json.dumps({"total_experiments": len(summary), "experiments": summary}, indent=2))
        return

    policy = ResourceSafetyPolicy(
        min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
        max_process_ram_gb=MAX_PROCESS_RAM_GB,
        max_vram_fraction=MAX_VRAM_FRACTION,
        min_free_disk_gb=MIN_FREE_DISK_GB,
        max_cpu_threads=args.threads,
    )
    preflight = preflight_ae(
        adjusted_configs,
        output_root=out_root,
        feature_cache_dir=cache_dir,
        device=args.device,
        policy=policy,
    )
    print(
        f"[AE] Preflight OK: device={preflight['device']} (gpu={preflight['detected_gpu']}) | "
        f"threads={preflight['cpu_threads']} | avail_ram={preflight['ram_vram']['sys_available_ram_mb']:.0f}MB | "
        f"free_disk={preflight['free_disk_gb']}GB | experiments={len(adjusted_configs)}"
    )

    guard = MemoryGuard(policy)
    results: List[Dict[str, Any]] = []
    counts = {"completed": 0, "skipped": 0, "failed": 0, "interrupted": 0}
    try:
        for idx, cfg in enumerate(adjusted_configs, start=1):
            print(f"[{idx}/{len(adjusted_configs)}] AE: {cfg.experiment_id}")
            try:
                res = run_ae_experiment(
                    cfg,
                    resume=resume,
                    overwrite=args.overwrite,
                    device=args.device,
                    num_workers=args.num_workers,
                    threads=args.threads,
                    pixel_batch_size=args.pixel_batch_size,
                    feature_batch_size=args.feature_batch_size,
                    feature_cache_dir=cache_dir,
                    max_train_samples=args.max_train_samples,
                    max_val_samples=args.max_val_samples,
                    memory_guard=guard,
                )
                results.append(res)
                if res.get("status") == "skipped_completed":
                    counts["skipped"] += 1
                else:
                    counts["completed"] += 1
            except KeyboardInterrupt:
                counts["interrupted"] += 1
                print(f"[INTERRUPTED] Stopped cleanly at '{cfg.experiment_id}'.")
                break
            except Exception as exc:
                counts["failed"] += 1
                results.append({"experiment_id": cfg.experiment_id, "status": "failed", "error": str(exc)})
                raise
    finally:
        atomic_write_json(
            {
                "pipeline": "ae",
                "counts": counts,
                "total_requested": len(adjusted_configs),
                "results": results,
            },
            os.path.join(out_root, "ae_run_summary.json"),
        )
        print(f"[AE SUMMARY] {counts}")


if __name__ == "__main__":
    main()
