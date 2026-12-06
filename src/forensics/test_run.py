"""Independent One-Click Test Evaluation Runner for the Forensics Pipeline.

Designed for direct execution via VS Code's "Run Python File" button (no CLI args
required) or via CLI flags. Loads a trained Forensics checkpoint, restores its
exact selected feature ordering and preprocessing configuration, loads the frozen
validation threshold from `validation_results.json`, evaluates on the untouched
`test` split (inference only), and saves Block 4 artifacts under:
  outputs/evaluation/forensic/<experiment_id>/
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

import numpy as np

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

# ==============================================================================
# USER CONFIGURATION (VS Code "Run Python File" One-Click Defaults)
# ==============================================================================
EXPERIMENT_DIR: str = "outputs/experiments/forensic_lgb_small_b111_r256_f100"
CHECKPOINT_NAME: str = "best_checkpoint.pt"
OUTPUT_ROOT: str = "outputs/evaluation/forensic"
FEATURE_CACHE_DIR: str = "outputs/feature_cache"
OVERWRITE_EXISTING: bool = False

DEVICE: str = "cpu"  # Forensics tabular evaluation runs on CPU
MAX_CPU_THREADS: int = 4
MIN_AVAILABLE_RAM_GB: float = 4.0
MAX_PROCESS_RAM_GB: float = 8.0
MIN_FREE_DISK_GB: float = 2.0
# ==============================================================================


def run_forensic_test_evaluation(
    experiment_dir: str = EXPERIMENT_DIR,
    checkpoint_name: str = CHECKPOINT_NAME,
    output_root: str = OUTPUT_ROOT,
    feature_cache_dir: Optional[str] = FEATURE_CACHE_DIR,
    overwrite: bool = OVERWRITE_EXISTING,
    threads: int = MAX_CPU_THREADS,
    max_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> Dict[str, Any]:
    """Evaluate a trained Forensics experiment on the untouched test split."""
    configure_cpu_threads(threads)
    exp_dir = resolve_repo_path(experiment_dir)
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"Forensics experiment directory not found: {exp_dir}")

    val_res_path = os.path.join(exp_dir, "validation_results.json")
    if not os.path.isfile(val_res_path):
        raise FileNotFoundError(
            f"Frozen validation threshold missing: '{val_res_path}'. "
            "Run Forensics training/validation before test evaluation."
        )

    with open(val_res_path, "r", encoding="utf-8") as f:
        val_res = json.load(f)
    frozen_threshold = float(val_res["frozen_threshold"])

    guard = memory_guard or MemoryGuard(
        ResourceSafetyPolicy(
            min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
            max_process_ram_gb=MAX_PROCESS_RAM_GB,
            min_free_disk_gb=MIN_FREE_DISK_GB,
            max_cpu_threads=threads,
        )
    )
    guard.check_ram(stage="forensic_test_preflight")

    evaluator = ModelEvaluator(
        experiment_dir=exp_dir,
        checkpoint_name=checkpoint_name,
        device="cpu",
    )
    if evaluator.config.pipeline != "forensic":
        raise ValueError(
            f"Expected pipeline='forensic', got '{evaluator.config.pipeline}' at '{exp_dir}'."
        )

    out_dir = os.path.join(resolve_repo_path(output_root), evaluator.config.experiment_id)
    check_disk_space(out_dir, min_free_gb=guard.policy.min_free_disk_gb)
    prepare_evaluation_dir(out_dir, overwrite=overwrite)
    check_writable_dir(out_dir)

    cache_resolved = resolve_repo_path(feature_cache_dir) if feature_cache_dir is not None else None
    print(
        f"[FORENSICS TEST] Experiment={evaluator.config.experiment_id} | "
        f"arch={evaluator.config.model_architecture} | thr={frozen_threshold:.6f} | device=cpu"
    )

    df_raw, input_dim = evaluator._predict_split(
        "test",
        max_samples=max_samples,
        num_workers=0,
        feature_cache_dir=cache_resolved,
    )
    pred_df = df_raw.rename(columns={"score": "raw_score"})[list(PREDICTION_COLUMNS)]

    selected_features = evaluator.extra_metadata.get("feature_names")
    if not selected_features:
        sel_json = os.path.join(exp_dir, "selected_features.json")
        if os.path.isfile(sel_json):
            with open(sel_json, "r", encoding="utf-8") as f:
                selected_features = json.load(f).get("features")

    ckpt_identity = {
        "checkpoint_path": evaluator.checkpoint_path,
        "checkpoint_compatibility_key": evaluator.config.checkpoint_compatibility_key(),
        "model_architecture": evaluator.config.model_architecture,
        "model_variant": evaluator.config.model_variant,
        "feature_count": input_dim,
        "selected_features": selected_features,
        "preprocessing_version": evaluator.config.preprocessing_version,
    }

    result = save_standard_test_outputs(
        out_dir=out_dir,
        experiment_id=evaluator.config.experiment_id,
        pipeline="forensic",
        pred_df=pred_df,
        frozen_threshold=frozen_threshold,
        checkpoint_identity=ckpt_identity,
        config_dict=evaluator.config.to_dict(),
        seed=evaluator.config.seed,
        split="test",
        extra_sections={"resource_snapshot": guard.snapshot()},
    )
    MemoryGuard.release()
    print(
        f"[FORENSICS TEST DONE] ROC-AUC={result['metrics']['roc_auc']:.4f} | "
        f"BalAcc={result['metrics']['balanced_accuracy']:.4f} | Saved to: {out_dir}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Forensics Test Evaluation Runner.")
    parser.add_argument("--experiment-dir", type=str, default=EXPERIMENT_DIR)
    parser.add_argument("--checkpoint-name", type=str, default=CHECKPOINT_NAME)
    parser.add_argument("--output-root", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--feature-cache-dir", type=str, default=FEATURE_CACHE_DIR)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_EXISTING)
    parser.add_argument("--threads", type=int, default=MAX_CPU_THREADS)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    run_forensic_test_evaluation(
        experiment_dir=args.experiment_dir,
        checkpoint_name=args.checkpoint_name,
        output_root=args.output_root,
        feature_cache_dir=args.feature_cache_dir,
        overwrite=args.overwrite,
        threads=args.threads,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
