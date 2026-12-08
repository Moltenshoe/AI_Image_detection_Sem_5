"""Independent One-Click Test Evaluation Runner for the Autoencoder (AE) Pipeline.

Supports all three AE modes (pixel, feature, hybrid). Loads the frozen
Real/AI autoencoders, feature extractor, fusion classifier (for hybrid), and
frozen validation threshold from `validation_results.json`. Performs inference
only on the untouched `test` split (never retrains or recalibrates) and saves
Block 4 artifacts under:
  outputs/evaluation/ae/<experiment_id>/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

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
from src.ae.evaluation import compute_class_error_stats, save_selected_residual_visualizations
from src.ae.feature_extractor import FeatureExtractorConfig, MobileNetV3FeatureExtractor
from src.ae.feature_trainer import load_feature_ae_from_checkpoint
from src.ae.inference import (
    DualAEInference,
    FeatureDualAEInference,
    HybridDetectorBundle,
)
from src.ae.trainer import load_ae_from_checkpoint, resolve_device
from src.data.split_dataset import SplitImageDataset
from src.data.deduplicated_manifest import expected_retained_count, retained_sample_idxs, DATASET_VERSION, manifest_dir
from src.evaluation.test_artifacts import prepare_evaluation_dir, save_standard_test_outputs
from src.experiments.config import ExperimentConfig
from src.training.resource_safety import (
    PREDICTION_COLUMNS,
    MemoryGuard,
    ResourceSafetyPolicy,
    check_disk_space,
    check_writable_dir,
    configure_cpu_threads,
    resolve_repo_path,
)

# ==============================================================================
# USER CONFIGURATION (VS Code "Run Python File" One-Click Defaults)
# ==============================================================================
EXPERIMENT_DIR: str = "outputs/experiments/hybrid_ae_v2_small"
OUTPUT_ROOT: str = "outputs/evaluation/ae"
OVERWRITE_EXISTING: bool = False

DEVICE: str = "auto"  # "auto" selects CUDA when available, else CPU
USE_AMP: bool = True
BATCH_SIZE: int = 8  # Conservative inference batch size for 4 GB VRAM
NUM_WORKERS: int = 2
MAX_CPU_THREADS: int = 4
MAX_VISUALIZATIONS_PER_CLASS: int = 4

MIN_AVAILABLE_RAM_GB: float = 4.0
MAX_PROCESS_RAM_GB: float = 8.0
MAX_VRAM_FRACTION: float = 0.88
MIN_FREE_DISK_GB: float = 2.0
# ==============================================================================


def _enrich_ae_test_predictions(
    raw_df: pd.DataFrame,
    score_col: str,
    meta_lookup: Dict[int, Dict[str, Any]],
) -> pd.DataFrame:
    df = raw_df.copy()
    df["sample_idx"] = df["sample_idx"].astype(int)
    df["split"] = "test"
    df["label_a"] = df["label_a"].astype(int)
    df["label_b"] = [int(meta_lookup.get(int(s), {}).get("label_b", -1)) for s in df["sample_idx"]]
    df["generator_name"] = [str(meta_lookup.get(int(s), {}).get("generator_name", "Unknown")) for s in df["sample_idx"]]
    df["raw_score"] = df[score_col].astype(np.float64)
    return df[list(PREDICTION_COLUMNS)].sort_values("sample_idx").reset_index(drop=True)


def _add_error_metadata(raw_df: pd.DataFrame, meta_lookup: Dict[int, Dict[str, Any]]) -> pd.DataFrame:
    df = raw_df.copy()
    df["label_b"] = [int(meta_lookup.get(int(s), {}).get("label_b", -1)) for s in df["sample_idx"]]
    df["generator_name"] = [str(meta_lookup.get(int(s), {}).get("generator_name", "Unknown")) for s in df["sample_idx"]]
    return df


def _save_reconstruction_error_plot(raw_df: pd.DataFrame, out_path: str, ae_mode: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if ae_mode == "pixel":
        columns = ("error_real", "error_ai")
    elif ae_mode == "feature":
        columns = ("error_feature_real", "error_feature_ai")
    else:
        columns = ("error_pixel_real", "error_pixel_ai")
    missing = [column for column in columns if column not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing reconstruction-error columns for {ae_mode} AE: {missing}")

    generators = sorted(raw_df["generator_name"].astype(str).unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, column, title in zip(
        axes,
        columns,
        ("Real AE reconstruction error", "AI AE reconstruction error"),
    ):
        groups = [raw_df.loc[raw_df["generator_name"].astype(str) == gen, column].to_numpy(dtype=float) for gen in generators]
        ax.boxplot(groups, tick_labels=generators, showfliers=False)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("Per-image MSE (log scale)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_ae_test_evaluation(
    experiment_dir: str = EXPERIMENT_DIR,
    output_root: str = OUTPUT_ROOT,
    overwrite: bool = OVERWRITE_EXISTING,
    device: str = DEVICE,
    use_amp: bool = USE_AMP,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    threads: int = MAX_CPU_THREADS,
    max_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> Dict[str, Any]:
    """Evaluate a trained AE (pixel, feature, or hybrid) experiment on the untouched test split."""
    configure_cpu_threads(threads)
    resolved_dev = resolve_device(device)
    amp_enabled = bool(use_amp and resolved_dev.type == "cuda")

    exp_dir = resolve_repo_path(experiment_dir)
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"AE experiment directory not found: {exp_dir}")

    cfg_path = os.path.join(exp_dir, "config.json")
    val_res_path = os.path.join(exp_dir, "validation_results.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Experiment config not found: {cfg_path}")
    if not os.path.isfile(val_res_path):
        raise FileNotFoundError(
            f"Frozen validation threshold missing: '{val_res_path}'. "
            "Run AE training/validation before test evaluation."
        )

    cfg = ExperimentConfig.load(cfg_path)
    if cfg.pipeline not in ("ae", "hybrid"):
        raise ValueError(f"Expected pipeline 'ae' or 'hybrid', got '{cfg.pipeline}'.")
    if manifest_dir() is None or cfg.dataset_version != DATASET_VERSION:
        raise ValueError("AE test evaluation requires the verified deduplicated manifest and matching dataset_version.")
    with open(val_res_path, "r", encoding="utf-8") as f:
        val_res = json.load(f)
    frozen_threshold = float(val_res["frozen_threshold"])
    ae_mode = cfg.feature_representation.get("ae_mode", "hybrid")

    guard = memory_guard or MemoryGuard(
        ResourceSafetyPolicy(
            min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
            max_process_ram_gb=MAX_PROCESS_RAM_GB,
            max_vram_fraction=MAX_VRAM_FRACTION,
            min_free_disk_gb=MIN_FREE_DISK_GB,
            max_cpu_threads=threads,
        )
    )
    guard.check_ram(stage="ae_test_preflight")
    guard.check_vram(resolved_dev, stage="ae_test_preflight")

    out_dir = os.path.join(resolve_repo_path(output_root), cfg.experiment_id)
    check_disk_space(out_dir, min_free_gb=guard.policy.min_free_disk_gb)
    prepare_evaluation_dir(out_dir, overwrite=overwrite)
    check_writable_dir(out_dir)

    if resolved_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_dev)

    print(
        f"[AE TEST] Experiment={cfg.experiment_id} | mode={ae_mode} | "
        f"thr={frozen_threshold:.6f} | device={resolved_dev}"
    )

    nw = max(0, min(int(num_workers), 2))
    pin = resolved_dev.type == "cuda"
    test_ds = AEDictAdapter(split="test", class_filter=None)
    if max_samples is not None and len(test_ds) > max_samples:
        test_ds_eval: Any = Subset(test_ds, list(range(int(max_samples))))
    else:
        test_ds_eval = test_ds
    loader_kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": nw,
        "pin_memory": pin,
    }
    if nw > 0:
        loader_kwargs["persistent_workers"] = False
        loader_kwargs["prefetch_factor"] = 2
    test_loader = DataLoader(test_ds_eval, **loader_kwargs)

    meta_records = SplitImageDataset(split="test", resolution=256).get_metadata_records()
    meta_lookup = {int(r["sample_idx"]): r for r in meta_records}
    inference_started = time.perf_counter()

    ckpt_identity: Dict[str, Any] = {"ae_mode": ae_mode}
    vis_paths: Dict[str, Any] = {}

    if ae_mode == "pixel":
        real_ckpt = os.path.join(cfg.checkpoint_dir, "real_ae_best.pt")
        ai_ckpt = os.path.join(cfg.checkpoint_dir, "ai_ae_best.pt")
        if not os.path.isfile(real_ckpt) or not os.path.isfile(ai_ckpt):
            raise FileNotFoundError(f"Missing Real/AI pixel AE checkpoints in {cfg.checkpoint_dir}")
        real_ae, _ = load_ae_from_checkpoint(real_ckpt, device=str(resolved_dev))
        ai_ae, _ = load_ae_from_checkpoint(ai_ckpt, device=str(resolved_dev))
        infer = DualAEInference(real_ae, ai_ae, device=str(resolved_dev), use_amp=amp_enabled)
        raw_df = infer.score_loader(test_loader, default_split="test")
        raw_df = _add_error_metadata(raw_df, meta_lookup)
        pred_df = _enrich_ae_test_predictions(raw_df, "score", meta_lookup)
        vis_paths = save_selected_residual_visualizations(
            real_ae,
            ai_ae,
            test_loader,
            out_dir=os.path.join(out_dir, "visualizations"),
            max_per_class=MAX_VISUALIZATIONS_PER_CLASS,
            device=str(resolved_dev),
        )
        ckpt_identity.update({"real_pixel_ckpt": real_ckpt, "ai_pixel_ckpt": ai_ckpt})
        del real_ae, ai_ae, infer

    elif ae_mode == "feature":
        real_ckpt = os.path.join(cfg.checkpoint_dir, "real_feature_ae_best.pt")
        ai_ckpt = os.path.join(cfg.checkpoint_dir, "ai_feature_ae_best.pt")
        if not os.path.isfile(real_ckpt) or not os.path.isfile(ai_ckpt):
            raise FileNotFoundError(f"Missing Real/AI feature AE checkpoints in {cfg.checkpoint_dir}")
        backbone = cfg.feature_representation.get("backbone", "mobilenet_v3_large")
        ext_cfg = FeatureExtractorConfig(backbone_name=backbone)
        extractor = MobileNetV3FeatureExtractor(
            backbone_name=backbone, config=ext_cfg, device=str(resolved_dev), use_amp=amp_enabled
        )
        real_fae, _ = load_feature_ae_from_checkpoint(real_ckpt, device=str(resolved_dev))
        ai_fae, _ = load_feature_ae_from_checkpoint(ai_ckpt, device=str(resolved_dev))
        infer_f = FeatureDualAEInference(real_fae, ai_fae, extractor=extractor, device=str(resolved_dev))
        raw_df, _ = infer_f.score_loader(test_loader, default_split="test")
        raw_df = _add_error_metadata(raw_df, meta_lookup)
        pred_df = _enrich_ae_test_predictions(raw_df, "score_feature", meta_lookup)
        ckpt_identity.update({"real_feature_ckpt": real_ckpt, "ai_feature_ckpt": ai_ckpt, "backbone": backbone})
        del real_fae, ai_fae, extractor, infer_f

    else:  # hybrid
        bundle_path = os.path.join(exp_dir, "hybrid_detector_bundle.pt")
        if not os.path.isfile(bundle_path):
            raise FileNotFoundError(f"Missing hybrid_detector_bundle.pt at '{bundle_path}'.")
        bundle = HybridDetectorBundle.load(bundle_path, device=str(resolved_dev), use_amp=amp_enabled)
        raw_df, _ = bundle.score_loader(test_loader, default_split="test", use_amp=amp_enabled)
        raw_df = _add_error_metadata(raw_df, meta_lookup)
        pred_df = _enrich_ae_test_predictions(raw_df, "score_hybrid", meta_lookup)
        vis_paths = save_selected_residual_visualizations(
            bundle.real_pixel_ae,
            bundle.ai_pixel_ae,
            test_loader,
            out_dir=os.path.join(out_dir, "visualizations"),
            max_per_class=MAX_VISUALIZATIONS_PER_CLASS,
            device=str(resolved_dev),
        )
        ckpt_identity.update({"bundle_path": bundle_path, "backbone": bundle.extractor.config.backbone_name})
        del bundle

    if resolved_dev.type == "cuda":
        torch.cuda.synchronize(resolved_dev)
    inference_seconds = time.perf_counter() - inference_started
    expected_ids = retained_sample_idxs("test") if max_samples is None else None
    if max_samples is None:
        actual_idxs = set(pred_df["sample_idx"].astype(int))
        if expected_ids is not None:
            if len(pred_df) != expected_retained_count("test") or actual_idxs != expected_ids:
                raise ValueError("AE test predictions do not match the duplicate-filtered test manifest exactly.")
        elif len(pred_df) != 45000 or actual_idxs != set(range(45000)):
            raise ValueError("AE test predictions do not cover every official test sample_idx exactly once.")
    raw_scores = pred_df["raw_score"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(raw_scores)):
        raise ValueError("AE test predictions contain NaN/Inf scores.")

    error_path = os.path.join(out_dir, "reconstruction_errors.parquet")
    raw_df.sort_values("sample_idx").to_parquet(error_path, index=False)
    error_plot_path = _save_reconstruction_error_plot(
        raw_df, os.path.join(out_dir, "reconstruction_error_by_generator.png"), ae_mode
    )
    ckpt_identity["reconstruction_errors_path"] = error_path
    err_stats = compute_class_error_stats(raw_df)
    inference_perf = {
        "num_samples": len(pred_df),
        "total_seconds": inference_seconds,
        "seconds_per_image": inference_seconds / max(len(pred_df), 1),
    }
    result = save_standard_test_outputs(
        out_dir=out_dir,
        experiment_id=cfg.experiment_id,
        pipeline=cfg.pipeline,
        pred_df=pred_df,
        frozen_threshold=frozen_threshold,
        checkpoint_identity=ckpt_identity,
        config_dict=cfg.to_dict(),
        seed=cfg.seed,
        split="test",
        extra_sections={
            "ae_reconstruction_error_stats": err_stats,
            "residual_visualizations": vis_paths,
            "resource_snapshot": guard.snapshot(device=resolved_dev),
            "inference_performance": inference_perf,
            "reconstruction_errors_path": error_path,
            "reconstruction_error_plot": error_plot_path,
            "evaluation_population": "duplicate-filtered official test subset — v1" if expected_ids is not None else "official test split",
            "dataset_version": cfg.dataset_version,
        },
    )
    MemoryGuard.release(resolved_dev)
    print(
        f"[AE TEST DONE] ROC-AUC={result['metrics']['roc_auc']:.4f} | "
        f"BalAcc={result['metrics']['balanced_accuracy']:.4f} | Saved to: {out_dir}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone AE Test Evaluation Runner.")
    parser.add_argument("--experiment-dir", type=str, default=EXPERIMENT_DIR)
    parser.add_argument("--output-root", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_EXISTING)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--threads", type=int, default=MAX_CPU_THREADS)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    run_ae_test_evaluation(
        experiment_dir=args.experiment_dir,
        output_root=args.output_root,
        overwrite=args.overwrite,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threads=args.threads,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
