"""Independent One-Click Test Evaluation Runner for the RGB Pipeline.

Designed for direct execution via VS Code's "Run Python File" button (no CLI args
required) or via CLI flags. Loads a trained RGB CNN checkpoint, restores its
architecture, input resolution, and mode (A/B/C/D) preprocessing, loads the
frozen validation threshold from `validation_results.json`, evaluates on the
untouched `test` split (inference only), and saves Block 4 artifacts under:
  outputs/evaluation/rgb/<experiment_id>/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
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

import torch

from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.test_artifacts import prepare_evaluation_dir, save_standard_test_outputs
from src.training.resource_safety import (
    PREDICTION_COLUMNS,
    MemoryGuard,
    ResourceSafetyPolicy,
    check_disk_space,
    check_writable_dir,
    configure_cpu_threads,
    resolve_repo_path,
)
from src.training.trainer import resolve_device

# ==============================================================================
# USER CONFIGURATION (VS Code "Run Python File" One-Click Defaults)
# ==============================================================================
EXPERIMENT_DIR: str = "outputs/experiments/rgb_mobilenet_v3_small_mode_D_r256_f100"
CHECKPOINT_NAME: str = "best_checkpoint.pt"
OUTPUT_ROOT: str = "outputs/evaluation/rgb"
OVERWRITE_EXISTING: bool = False

DEVICE: str = "auto"  # "auto" selects CUDA when available, else CPU
BATCH_SIZE: int = 16  # Conservative inference batch size for 4 GB VRAM
NUM_WORKERS: int = 2
MAX_CPU_THREADS: int = 4
MIN_AVAILABLE_RAM_GB: float = 4.0
MAX_PROCESS_RAM_GB: float = 8.0
MAX_VRAM_FRACTION: float = 0.88
MIN_FREE_DISK_GB: float = 2.0
# ==============================================================================


def run_rgb_test_evaluation(
    experiment_dir: str = EXPERIMENT_DIR,
    checkpoint_name: str = CHECKPOINT_NAME,
    output_root: str = OUTPUT_ROOT,
    overwrite: bool = OVERWRITE_EXISTING,
    device: str = DEVICE,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    threads: int = MAX_CPU_THREADS,
    max_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> Dict[str, Any]:
    """Evaluate a trained RGB CNN experiment on the untouched test split."""
    configure_cpu_threads(threads)
    resolved_dev = resolve_device(device)

    exp_dir = resolve_repo_path(experiment_dir)
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"RGB experiment directory not found: {exp_dir}")

    val_res_path = os.path.join(exp_dir, "validation_results.json")
    if not os.path.isfile(val_res_path):
        raise FileNotFoundError(
            f"Frozen validation threshold missing: '{val_res_path}'. "
            "Run RGB training/validation before test evaluation."
        )

    with open(val_res_path, "r", encoding="utf-8") as f:
        val_res = json.load(f)
    frozen_threshold = float(val_res["frozen_threshold"])

    guard = memory_guard or MemoryGuard(
        ResourceSafetyPolicy(
            min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
            max_process_ram_gb=MAX_PROCESS_RAM_GB,
            max_vram_fraction=MAX_VRAM_FRACTION,
            min_free_disk_gb=MIN_FREE_DISK_GB,
            max_cpu_threads=threads,
        )
    )
    guard.check_ram(stage="rgb_test_preflight")
    guard.check_vram(resolved_dev, stage="rgb_test_preflight")

    evaluator = ModelEvaluator(
        experiment_dir=exp_dir,
        checkpoint_name=checkpoint_name,
        device=str(resolved_dev),
    )
    if evaluator.config.pipeline != "rgb":
        raise ValueError(
            f"Expected pipeline='rgb', got '{evaluator.config.pipeline}' at '{exp_dir}'."
        )
    evaluator.config.batch_size = min(int(batch_size), int(evaluator.config.batch_size))

    out_dir = os.path.join(resolve_repo_path(output_root), evaluator.config.experiment_id)
    check_disk_space(out_dir, min_free_gb=guard.policy.min_free_disk_gb)
    prepare_evaluation_dir(out_dir, overwrite=overwrite)
    check_writable_dir(out_dir)

    if resolved_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_dev)

    print(
        f"[RGB TEST] Experiment={evaluator.config.experiment_id} | "
        f"arch={evaluator.config.model_architecture}-{evaluator.config.model_variant} | "
        f"mode={evaluator.config.feature_representation.get('mode')} | "
        f"r={evaluator.config.resolution} | thr={frozen_threshold:.6f} | device={resolved_dev}"
    )

    nw = max(0, min(int(num_workers), 2))
    df_raw, _ = evaluator._predict_split(
        "test",
        max_samples=max_samples,
        num_workers=nw,
    )
    pred_df = df_raw.rename(columns={"score": "raw_score"})[list(PREDICTION_COLUMNS)]

    ckpt_identity = {
        "checkpoint_path": evaluator.checkpoint_path,
        "checkpoint_compatibility_key": evaluator.config.checkpoint_compatibility_key(),
        "model_architecture": evaluator.config.model_architecture,
        "model_variant": evaluator.config.model_variant,
        "rgb_mode": evaluator.config.feature_representation.get("mode"),
        "resolution": evaluator.config.resolution,
        "preprocessing_version": evaluator.config.preprocessing_version,
    }

    result = save_standard_test_outputs(
        out_dir=out_dir,
        experiment_id=evaluator.config.experiment_id,
        pipeline="rgb",
        pred_df=pred_df,
        frozen_threshold=frozen_threshold,
        checkpoint_identity=ckpt_identity,
        config_dict=evaluator.config.to_dict(),
        seed=evaluator.config.seed,
        split="test",
        extra_sections={"resource_snapshot": guard.snapshot(device=resolved_dev)},
    )
    del evaluator
    MemoryGuard.release(resolved_dev)
    print(
        f"[RGB TEST DONE] ROC-AUC={result['metrics']['roc_auc']:.4f} | "
        f"BalAcc={result['metrics']['balanced_accuracy']:.4f} | Saved to: {out_dir}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone RGB Test Evaluation Runner.")
    parser.add_argument("--experiment-dir", type=str, default=EXPERIMENT_DIR)
    parser.add_argument("--checkpoint-name", type=str, default=CHECKPOINT_NAME)
    parser.add_argument("--output-root", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_EXISTING)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--threads", type=int, default=MAX_CPU_THREADS)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    run_rgb_test_evaluation(
        experiment_dir=args.experiment_dir,
        checkpoint_name=args.checkpoint_name,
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
