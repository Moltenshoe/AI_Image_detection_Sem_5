"""Independent One-Click Multi-Experiment Training Runner for the RGB Pipeline.

Designed for direct execution via VS Code's "Run Python File" button (no CLI args
required) or via CLI flags. Executes all configured RGB experiments sequentially
with strict RAM, VRAM, and CPU thread safeguards, bounded DataLoader workers,
atomic checkpointing, safe resumption, 3-way validation reconciliation, and
Block 4 / Late-Fusion compatible outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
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
from torch.utils.data import DataLoader

from src.data.deduplicated_manifest import DATASET_VERSION, manifest_dir
from src.data.split_dataset import (
    SUPPORTED_RESOLUTIONS,
    SUPPORTED_TRAIN_FRACTIONS,
    SplitImageDataset,
)
from src.evaluation.evaluator import ModelEvaluator
from src.experiments.config import ExperimentConfig
from src.experiments.registry import ExperimentRegistry, build_default_registry
from src.fusion.late_fusion import get_fusion_validation_partitions
from src.rgb.split_dataset import MODE_CHANNELS, RGBSplitDataset
from src.rgb.input_contract import resolve_input_kind
from src.rgb.pid_cache import configured_pid_cache
from src.training.models import build_model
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
from src.data.parquet_rows import group_shuffled_sampler
from src.training.trainer import PyTorchTrainer, resolve_device

# ==============================================================================
# USER CONFIGURATION (VS Code "Run Python File" One-Click Defaults)
# ==============================================================================
RUN_MODE: str = "all"  # Options: "all", "group", "selected"
SELECTED_GROUP: Optional[str] = None  # Used when RUN_MODE == "group"
SELECTED_EXPERIMENT_IDS: Optional[List[str]] = None  # Used when RUN_MODE == "selected"
RESUME_BY_DEFAULT: bool = True  # Safely skip verified completed runs & resume incomplete
OVERWRITE_COMPLETED: bool = False  # Never overwrite completed runs unless explicitly True

DEVICE: str = "auto"  # "auto" selects CUDA when available, else CPU
USE_AMP: bool = True  # Mixed precision on CUDA to reduce 4 GB VRAM pressure
INITIAL_BATCH_SIZE: Optional[int] = 16  # Conservative batch size for 4 GB VRAM (None = config default)
MAX_BATCH_SIZE: int = 32  # Hard ceiling on batch size
NUM_WORKERS: int = 2  # Bounded DataLoader workers (0 or 2 recommended)
MAX_CPU_THREADS: int = 4

MIN_AVAILABLE_RAM_GB: float = 4.0
MAX_PROCESS_RAM_GB: float = 8.0
MAX_VRAM_FRACTION: float = 0.88
MIN_FREE_DISK_GB: float = 2.0

OUTPUT_ROOT: str = "outputs/experiments"
# ==============================================================================

REQUIRED_RGB_PACKAGES: Tuple[str, ...] = (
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
SUPPORTED_RGB_MODELS: Tuple[str, ...] = ("mobilenet_v3", "shufflenet_v2")


def _setup_logger(log_path: str, experiment_id: str) -> logging.Logger:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    logger = logging.getLogger(f"rgb.train_run.{experiment_id}")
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


def _hash_records(records: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(f"{int(r['sample_idx'])}:{r['image_id']}\n".encode("utf-8"))
    return h.hexdigest()[:16]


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


def preflight_rgb(
    configs: Sequence[ExperimentConfig],
    output_root: str = OUTPUT_ROOT,
    device: str = DEVICE,
    policy: Optional[ResourceSafetyPolicy] = None,
) -> Dict[str, Any]:
    """Verify dependencies, datasets, disk space, permissions, RAM, and weights before training."""
    pol = policy or ResourceSafetyPolicy(
        min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
        max_process_ram_gb=MAX_PROCESS_RAM_GB,
        max_vram_fraction=MAX_VRAM_FRACTION,
        min_free_disk_gb=MIN_FREE_DISK_GB,
        max_cpu_threads=MAX_CPU_THREADS,
    )
    versions = check_python_dependencies(REQUIRED_RGB_PACKAGES)

    proc_train_dir = resolve_repo_path("data/processed/train")
    raw_dir = resolve_repo_path("data/defactify/data")
    out_dir = resolve_repo_path(output_root)

    if not os.path.isfile(os.path.join(proc_train_dir, "manifest.json")):
        raise FileNotFoundError(f"Missing processed train manifest in: {proc_train_dir}")
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Missing raw Defactify data directory: {raw_dir}")

    # Verify pretrained weights locally only if any experiment requests pretrained=True
    pretrained_backbones: List[str] = []
    for cfg in configs:
        if cfg.model_params.get("pretrained", False) and cfg.model_architecture == "mobilenet_v3":
            bb = f"mobilenet_v3_{cfg.model_variant}"
            if bb not in pretrained_backbones:
                pretrained_backbones.append(bb)
    if pretrained_backbones:
        check_local_torchvision_weights(pretrained_backbones)

    free_gb = check_disk_space(out_dir, min_free_gb=pol.min_free_disk_gb)
    check_writable_dir(out_dir)

    resolved_dev = resolve_device(device)
    guard = MemoryGuard(pol)
    snap = guard.check_ram(stage="rgb_preflight")
    if resolved_dev.type == "cuda":
        snap = guard.snapshot(device=resolved_dev)

    return {
        "pipeline": "rgb",
        "device": str(resolved_dev),
        "cuda_available": torch.cuda.is_available(),
        "detected_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_threads": pol.max_cpu_threads,
        "free_disk_gb": free_gb,
        "ram_vram": snap,
        "package_versions": versions,
    }


def validate_rgb_experiment_config(config: ExperimentConfig) -> Dict[str, Any]:
    """Validate RGB ExperimentConfig fields and mode/resolution/fraction."""
    if config.pipeline != "rgb":
        raise ValueError(f"RGB runner only accepts pipeline='rgb', got '{config.pipeline}'.")
    if config.model_architecture not in SUPPORTED_RGB_MODELS:
        raise ValueError(
            f"Unsupported RGB model_architecture '{config.model_architecture}'. "
            f"Supported: {SUPPORTED_RGB_MODELS}."
        )
    if config.resolution not in SUPPORTED_RESOLUTIONS:
        raise ValueError(f"Unsupported resolution {config.resolution}.")
    if float(config.train_fraction) not in SUPPORTED_TRAIN_FRACTIONS:
        raise ValueError(f"Unsupported train_fraction {config.train_fraction}.")
    input_kind = resolve_input_kind(config.feature_representation)
    return {"input_kind": input_kind, "in_channels": MODE_CHANNELS[input_kind]}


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
        os.path.join(exp_dir, "checkpoints", "best_checkpoint.pt"),
        os.path.join(exp_dir, "training_history.json"),
        os.path.join(exp_dir, "validation_results.json"),
        os.path.join(exp_dir, "validation_predictions.parquet"),
    )
    if not all(os.path.isfile(p) for p in required):
        return False

    if expected_config is not None:
        saved_cfg = ExperimentConfig.load(os.path.join(exp_dir, "config.json"))
        if saved_cfg.checkpoint_compatibility_key() != expected_config.checkpoint_compatibility_key():
            raise ValueError(
                f"Completed RGB experiment at '{exp_dir}' has incompatible config "
                f"(saved={saved_cfg.checkpoint_compatibility_key()}, "
                f"expected={expected_config.checkpoint_compatibility_key()})."
            )
        if float(saved_cfg.train_fraction) != float(expected_config.train_fraction) or int(saved_cfg.seed) != int(expected_config.seed):
            raise ValueError(
                f"Completed RGB experiment at '{exp_dir}' has mismatched train_fraction/seed."
            )
    return True


def run_rgb_experiment(
    config: ExperimentConfig,
    resume: bool = False,
    overwrite: bool = False,
    device: str = DEVICE,
    num_workers: int = NUM_WORKERS,
    threads: int = MAX_CPU_THREADS,
    initial_batch_size: Optional[int] = INITIAL_BATCH_SIZE,
    max_batch_size: int = MAX_BATCH_SIZE,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> Dict[str, Any]:
    """Execute a single RGB experiment sequentially (train + validation only)."""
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
        raise RuntimeError("Set MINOR_DEDUP_MANIFEST_DIR to the verified deduplicated manifest before RGB training.")
    cfg.dataset_version = DATASET_VERSION
    cfg.output_dir = resolve_repo_path(cfg.output_dir)
    cfg.checkpoint_dir = resolve_repo_path(cfg.checkpoint_dir)
    cfg.use_amp = bool(USE_AMP and resolved_dev.type == "cuda")

    requested_bs = int(cfg.batch_size)
    effective_bs = requested_bs
    if initial_batch_size is not None:
        effective_bs = min(effective_bs, int(initial_batch_size))
    effective_bs = min(effective_bs, int(max_batch_size))
    cfg.batch_size = max(1, effective_bs)

    rgb_info = validate_rgb_experiment_config(cfg)
    input_kind = rgb_info["input_kind"]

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
            f"Completed RGB experiment already exists at '{exp_dir}'. "
            "Pass --resume to skip or --overwrite to re-run."
        )

    logger = _setup_logger(log_path, cfg.experiment_id)
    if resolved_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_dev)
    snap_start = guard.snapshot(device=resolved_dev)
    t0 = time.perf_counter()

    model = trainer = evaluator = None
    tr_ds = va_es_ds = va_full_ds = None
    tr_loader = va_es_loader = va_full_loader = None

    try:
        logger.info(
            "Starting RGB '%s' | arch=%s-%s | input=%s (%dch) | r=%d | frac=%.2f | bs=%d (req=%d) | dev=%s | RAM=%.1fMB",
            cfg.experiment_id,
            cfg.model_architecture,
            cfg.model_variant,
            input_kind,
            rgb_info["in_channels"],
            cfg.resolution,
            cfg.train_fraction,
            cfg.batch_size,
            requested_bs,
            resolved_dev,
            snap_start["process_rss_mb"],
        )
        atomic_write_json(
            {
                "experiment_id": cfg.experiment_id,
                "status": "running",
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "device": str(resolved_dev),
                "requested_batch_size": requested_bs,
                "actual_batch_size": cfg.batch_size,
                "num_workers": int(num_workers),
                "cpu_threads": int(threads),
                "snapshot_start": snap_start,
            },
            meta_path,
        )

        tr_ds = RGBSplitDataset(
            split="train",
            input_kind=input_kind,
            pid_cache=configured_pid_cache(cfg.resolution, "train") if input_kind == "rgb_pid" else None,
            resolution=cfg.resolution,
            train_fraction=cfg.train_fraction,
            subset_seed=cfg.seed,
            return_metadata=False,
        )
        tr_records = tr_ds.get_metadata_records()
        if max_train_samples is not None and len(tr_ds) > max_train_samples:
            tr_records = tr_records[:max_train_samples]
            tr_ds = torch.utils.data.Subset(tr_ds, list(range(int(max_train_samples))))  # type: ignore[assignment]

        # Reconcile validation with 3-way split (3,600 ae_val / 2,700 fusion_cal / 2,700 threshold_sel)
        val_protocol_mode = "full_validation"
        thr_allowed_set: Optional[set[int]] = None
        if max_val_samples is None:
            val_parts = get_fusion_validation_partitions(seed=cfg.seed)
            es_idxs = val_parts["ae_val"]
            thr_allowed_set = set(val_parts["threshold_sel"])
            va_es_ds = RGBSplitDataset(
                split="validation",
                input_kind=input_kind,
                pid_cache=configured_pid_cache(cfg.resolution, "validation") if input_kind == "rgb_pid" else None,
                resolution=cfg.resolution,
                train_fraction=1.0,
                return_metadata=False,
                allowed_sample_idxs=es_idxs,
            )
            val_protocol_mode = f"three_way_{len(val_parts['ae_val'])}_{len(val_parts['fusion_cal'])}_{len(val_parts['threshold_sel'])}_deduplicated"
        else:
            va_es_base = RGBSplitDataset(
                split="validation",
                input_kind=input_kind,
                pid_cache=configured_pid_cache(cfg.resolution, "validation") if input_kind == "rgb_pid" else None,
                resolution=cfg.resolution,
                train_fraction=1.0,
                return_metadata=False,
            )
            va_es_ds = torch.utils.data.Subset(va_es_base, list(range(min(len(va_es_base), int(max_val_samples)))))

        pin = resolved_dev.type == "cuda"
        tr_loader = _make_bounded_loader(
            tr_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=num_workers, seed=cfg.seed, pin_memory=pin
        )
        va_es_loader = _make_bounded_loader(
            va_es_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers, seed=cfg.seed, pin_memory=pin
        )

        model = build_model(cfg)
        extra_meta = {
            "rgb_input": input_kind,
            "requested_batch_size": requested_bs,
            "actual_batch_size": cfg.batch_size,
            "train_sample_count": len(tr_records),
            "train_identity_hash": _hash_records(tr_records),
            "validation_partition_mode": val_protocol_mode,
        }
        def _log_epoch_progress(event: Dict[str, Any]) -> None:
            resources = event.get("resources", {})
            logger.info(
                "stage=train config=%s epoch=%d/%d train_loss=%.6f val_loss=%.6f lr=%.3g "
                "best_epoch=%d early_stop_wait=%d/%d elapsed_epoch=%.1fs eta=%.1fh "
                "samples=%d/%d rss=%.0fMB ram_available=%.0fMB vram=%.0f/%.0fMB checkpoint=%s",
                cfg.experiment_id,
                event["epoch_number"],
                event["total_epochs"],
                event["train_loss"],
                event["val_loss"],
                event["lr"],
                event["best_epoch"] + 1,
                event["epochs_without_improvement"],
                event["early_stopping_patience"],
                event["epoch_duration_sec"],
                event["estimated_remaining_sec"] / 3600.0,
                event["samples_seen"],
                event["train_samples_per_epoch"] * event["epoch_number"],
                resources.get("process_rss_mb", 0.0),
                resources.get("sys_available_ram_mb", 0.0),
                resources.get("cuda_allocated_mb", 0.0),
                resources.get("cuda_total_vram_mb", 0.0),
                event["checkpoint_status"],
            )
            for handler in logger.handlers:
                handler.flush()

        trainer = PyTorchTrainer(
            model,
            cfg,
            device=str(resolved_dev),
            extra_metadata=extra_meta,
            memory_guard=guard,
            progress_callback=_log_epoch_progress,
        )
        train_summary = trainer.fit(tr_loader, va_es_loader, resume=resume)

        # Free training loader/model before evaluation
        del tr_loader, va_es_loader, tr_ds, va_es_ds, trainer, model
        tr_loader = va_es_loader = tr_ds = va_es_ds = trainer = model = None
        MemoryGuard.release(resolved_dev)

        # Canonical validation prediction table — single inference pass (P1/P4)
        evaluator = ModelEvaluator(experiment_dir=exp_dir, device=str(resolved_dev))
        pred_raw_df, _ = evaluator._predict_split(
            "validation", max_samples=max_val_samples, num_workers=num_workers
        )
        pred_df = pred_raw_df.rename(columns={"score": "raw_score"})[list(PREDICTION_COLUMNS)]
        pred_df = validate_prediction_dataframe(pred_df, expected_split="validation")

        # Consistent validation results built from the canonical table above.
        # Frozen threshold selected exclusively on threshold_sel sample IDs (never touches test).
        val_results = evaluator.evaluate_validation(
            threshold_criterion="balanced_accuracy",
            max_samples=max_val_samples,
            num_workers=num_workers,
            run_robustness=False,
            pred_df=pred_df,
            threshold_sel_ids=sorted(thr_allowed_set) if thr_allowed_set is not None else None,
        )

        val_pred_path = os.path.join(exp_dir, "validation_predictions.parquet")
        atomic_write_parquet(pred_df, val_pred_path)

        snap_end = guard.snapshot(device=resolved_dev)
        elapsed = round(time.perf_counter() - t0, 3)

        final_meta = {
            "experiment_id": cfg.experiment_id,
            "status": "completed",
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "duration_sec": elapsed,
            "device": str(resolved_dev),
            "requested_batch_size": requested_bs,
            "actual_batch_size": cfg.batch_size,
            "num_workers": int(num_workers),
            "cpu_threads": int(threads),
            "validation_partition_mode": val_protocol_mode,
            "train_samples": len(tr_records),
            "val_samples": int(len(pred_df)),
            "frozen_threshold": float(val_results["frozen_threshold"]),
            "val_roc_auc": float(val_results["metrics"]["roc_auc"]),
            "val_pr_auc": float(val_results["metrics"]["pr_auc"]),
            "val_f1_score": float(val_results["metrics"]["f1_score"]),
            "snapshot_start": snap_start,
            "snapshot_end": snap_end,
            "train_summary": train_summary,
            "validation_predictions_path": val_pred_path,
        }
        atomic_write_json(final_meta, meta_path)
        logger.info(
            "Completed RGB '%s' in %.2fs | val_roc_auc=%.4f | thr=%.4f | RSS=%.1fMB",
            cfg.experiment_id,
            elapsed,
            val_results["metrics"]["roc_auc"],
            val_results["frozen_threshold"],
            snap_end["process_rss_mb"],
        )
        return final_meta

    except Exception as exc:
        logger.exception("RGB experiment '%s' failed: %s", cfg.experiment_id, exc)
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
        del model, trainer, evaluator, tr_loader, va_es_loader, va_full_loader, tr_ds, va_es_ds, va_full_ds
        MemoryGuard.release(resolved_dev)
        _close_logger(logger)


def _select_rgb_configs(
    reg: ExperimentRegistry,
    experiment_id: Optional[str] = None,
    group: Optional[str] = None,
    run_all: bool = False,
) -> List[ExperimentConfig]:
    if experiment_id is not None:
        cfg = reg.get(experiment_id)
        if cfg.pipeline != "rgb":
            raise ValueError(f"Experiment '{experiment_id}' belongs to '{cfg.pipeline}', not 'rgb'.")
        return [cfg]
    if group is not None:
        cfgs = reg.filter(pipeline="rgb", group=group)
        if not cfgs:
            raise ValueError(f"No RGB experiments found in group '{group}'.")
        return cfgs
    if run_all:
        return reg.filter(pipeline="rgb")
    raise ValueError("Provide --experiment-id, --group, --all, or --list.")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-Click Safe RGB Multi-Experiment Training Runner.")
    parser.add_argument("--list", action="store_true", help="List all registered RGB experiments and exit.")
    parser.add_argument("--experiment-id", type=str, default=None)
    parser.add_argument("--group", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_COMPLETED)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--threads", type=int, default=MAX_CPU_THREADS)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--batch-size", type=int, default=INITIAL_BATCH_SIZE)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    reg = build_default_registry()

    if args.list:
        rgb_cfgs = reg.filter(pipeline="rgb")
        for cfg in rgb_cfgs:
            print(
                f"{cfg.experiment_id}  [group={cfg.group} | arch={cfg.model_architecture}-{cfg.model_variant} | "
                f"rep={cfg.feature_representation} | r={cfg.resolution} | frac={cfg.train_fraction}]"
            )
        print(f"Total registered RGB experiments: {len(rgb_cfgs)}")
        return

    resume = RESUME_BY_DEFAULT if (args.resume is None and not args.no_resume) else bool(args.resume)
    if not any([args.experiment_id, args.group, args.all]):
        if RUN_MODE == "selected" and SELECTED_EXPERIMENT_IDS:
            configs = [reg.get(eid) for eid in SELECTED_EXPERIMENT_IDS]
        elif RUN_MODE == "group" and SELECTED_GROUP:
            configs = _select_rgb_configs(reg, group=SELECTED_GROUP)
        else:
            configs = _select_rgb_configs(reg, run_all=True)
    else:
        configs = _select_rgb_configs(
            reg, experiment_id=args.experiment_id, group=args.group, run_all=args.all
        )

    out_root = resolve_repo_path(args.output_dir)
    adjusted_configs: List[ExperimentConfig] = []
    for cfg in configs:
        c = ExperimentConfig.from_dict(cfg.to_dict())
        if manifest_dir() is None:
            raise RuntimeError("Set MINOR_DEDUP_MANIFEST_DIR to the verified deduplicated manifest before RGB training.")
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
                "group": c.group,
                "arch": f"{c.model_architecture}-{c.model_variant}",
                "input": resolve_input_kind(c.feature_representation),
                "resolution": c.resolution,
                "train_fraction": c.train_fraction,
                "batch_size": min(c.batch_size, args.batch_size or c.batch_size, MAX_BATCH_SIZE),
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
    preflight = preflight_rgb(adjusted_configs, output_root=out_root, device=args.device, policy=policy)
    print(
        f"[RGB] Preflight OK: device={preflight['device']} (gpu={preflight['detected_gpu']}) | "
        f"threads={preflight['cpu_threads']} | avail_ram={preflight['ram_vram']['sys_available_ram_mb']:.0f}MB | "
        f"free_disk={preflight['free_disk_gb']}GB | experiments={len(adjusted_configs)}"
    )

    guard = MemoryGuard(policy)
    results: List[Dict[str, Any]] = []
    counts = {"completed": 0, "skipped": 0, "failed": 0, "interrupted": 0}
    try:
        for idx, cfg in enumerate(adjusted_configs, start=1):
            print(f"[{idx}/{len(adjusted_configs)}] RGB: {cfg.experiment_id}")
            try:
                res = run_rgb_experiment(
                    cfg,
                    resume=resume,
                    overwrite=args.overwrite,
                    device=args.device,
                    num_workers=args.num_workers,
                    threads=args.threads,
                    initial_batch_size=args.batch_size,
                    max_batch_size=MAX_BATCH_SIZE,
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
                "pipeline": "rgb",
                "counts": counts,
                "total_requested": len(adjusted_configs),
                "results": results,
            },
            os.path.join(out_root, "rgb_run_summary.json"),
        )
        print(f"[RGB SUMMARY] {counts}")


if __name__ == "__main__":
    main()
