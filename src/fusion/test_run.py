"""Independent One-Click Test Evaluation Runner for Unified Three-Pipeline Late Fusion.

Designed for direct execution via VS Code's "Run Python File" button (no CLI args
required) or via CLI flags. Loads:
  1. Trained Forensics, RGB, and AE checkpoints (or their test predictions)
  2. Already-calibrated fusion artifacts (`fusion_*.pkl` and `fusion_validation_results.json`)
     fitted strictly on validation (`fusion_cal` / `threshold_sel`), never on test data.
Evaluates all individual pipelines + fusion variants (`equal_weight`, `learned_weighted`,
`logistic_stacking`) on the untouched `test` split, verifies sample alignment, and saves
Block 4 artifacts under:
  outputs/evaluation/fusion/<run_name>/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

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
import pyarrow.parquet as pq

from src.evaluation.report import generate_fusion_markdown_report
from src.evaluation.test_artifacts import prepare_evaluation_dir, save_standard_test_outputs
from src.fusion.evaluation import FUSION_METHODS, _evaluate_system, compute_complementarity_analysis
from src.fusion.late_fusion import UnifiedLateFusionEnsemble
from src.fusion.predictors import align_pipeline_predictions, predict_ae_bundle, predict_forensic_or_rgb
from src.training.resource_safety import (
    PREDICTION_COLUMNS,
    MemoryGuard,
    ResourceSafetyPolicy,
    atomic_write_json,
    check_disk_space,
    check_writable_dir,
    configure_cpu_threads,
    resolve_repo_path,
)
from src.training.trainer import resolve_device

# ==============================================================================
# USER CONFIGURATION (VS Code "Run Python File" One-Click Defaults)
# ==============================================================================
RUN_NAME: str = "unified_late_fusion_v1"
FORENSIC_EXP_DIR: str = "outputs/experiments/forensic_lgb_small_b111_r256_f100"
RGB_EXP_DIR: str = "outputs/experiments/rgb_mobilenet_v3_small_mode_D_r256_f100"
AE_EXP_DIR: str = "outputs/experiments/hybrid_ae_v2_small"
FUSION_CAL_DIR: str = "outputs/fusion"  # Directory containing pre-calibrated fusion_*.pkl & fusion_validation_results.json
PRIMARY_FUSION_METHOD: str = "logistic_stacking"  # "equal_weight", "learned_weighted", or "logistic_stacking"
OUTPUT_ROOT: str = "outputs/evaluation/fusion"
OVERWRITE_EXISTING: bool = False

# Optional: if pre-computed test predictions.parquet already exist from individual test_run.py runs,
# pass their paths (or leave None to compute via predictor interfaces from the saved checkpoints).
FORENSIC_TEST_PRED_PATH: Optional[str] = None
RGB_TEST_PRED_PATH: Optional[str] = None
AE_TEST_PRED_PATH: Optional[str] = None

DEVICE: str = "auto"
BATCH_SIZE: int = 16
NUM_WORKERS: int = 2
MAX_CPU_THREADS: int = 4
MIN_AVAILABLE_RAM_GB: float = 4.0
MAX_PROCESS_RAM_GB: float = 8.0
MAX_VRAM_FRACTION: float = 0.88
MIN_FREE_DISK_GB: float = 2.0
# ==============================================================================


def _load_or_predict_test(
    pred_path: Optional[str],
    pipeline: str,
    exp_dir: str,
    device: str,
    batch_size: int,
    num_workers: int,
    max_samples: Optional[int],
) -> pd.DataFrame:
    if pred_path is not None:
        p = resolve_repo_path(pred_path)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Precomputed {pipeline} test predictions not found: {p}")
        df = pq.read_table(p).to_pandas()
        if max_samples is not None and len(df) > max_samples:
            df = df.iloc[: int(max_samples)].reset_index(drop=True)
        return df

    resolved_exp = resolve_repo_path(exp_dir)
    if pipeline in ("forensic", "rgb"):
        if not os.path.isdir(resolved_exp):
            raise FileNotFoundError(f"{pipeline} experiment directory not found: {resolved_exp}")
        return predict_forensic_or_rgb(
            resolved_exp,
            split="test",
            max_samples=max_samples,
            num_workers=num_workers if pipeline == "rgb" else 0,
            device="cpu" if pipeline == "forensic" else device,
        )

    bundle_path = os.path.join(resolved_exp, "hybrid_detector_bundle.pt")
    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(f"AE HybridDetectorBundle not found: {bundle_path}")
    return predict_ae_bundle(
        bundle_path,
        split="test",
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        max_samples=max_samples,
    )


def _load_frozen_individual_threshold(exp_dir: str, name: str) -> float:
    val_path = os.path.join(resolve_repo_path(exp_dir), "validation_results.json")
    if not os.path.isfile(val_path):
        raise FileNotFoundError(
            f"Missing frozen validation threshold for {name}: '{val_path}'. "
            "Run validation before late-fusion test evaluation."
        )
    with open(val_path, "r", encoding="utf-8") as f:
        return float(json.load(f)["frozen_threshold"])


def run_fusion_test_evaluation(
    run_name: str = RUN_NAME,
    forensic_exp_dir: str = FORENSIC_EXP_DIR,
    rgb_exp_dir: str = RGB_EXP_DIR,
    ae_exp_dir: str = AE_EXP_DIR,
    fusion_cal_dir: str = FUSION_CAL_DIR,
    primary_method: str = PRIMARY_FUSION_METHOD,
    output_root: str = OUTPUT_ROOT,
    overwrite: bool = OVERWRITE_EXISTING,
    forensic_test_pred_path: Optional[str] = FORENSIC_TEST_PRED_PATH,
    rgb_test_pred_path: Optional[str] = RGB_TEST_PRED_PATH,
    ae_test_pred_path: Optional[str] = AE_TEST_PRED_PATH,
    device: str = DEVICE,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    threads: int = MAX_CPU_THREADS,
    max_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> Dict[str, Any]:
    """Evaluate calibrated 3-pipeline late fusion on the untouched test split (inference only)."""
    configure_cpu_threads(threads)
    resolved_dev = resolve_device(device)

    guard = memory_guard or MemoryGuard(
        ResourceSafetyPolicy(
            min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
            max_process_ram_gb=MAX_PROCESS_RAM_GB,
            max_vram_fraction=MAX_VRAM_FRACTION,
            min_free_disk_gb=MIN_FREE_DISK_GB,
            max_cpu_threads=threads,
        )
    )
    guard.check_ram(stage="fusion_test_preflight")
    guard.check_vram(resolved_dev, stage="fusion_test_preflight")

    cal_dir = resolve_repo_path(fusion_cal_dir)
    if not os.path.isdir(cal_dir):
        raise FileNotFoundError(
            f"Calibrated fusion directory not found: '{cal_dir}'. "
            "Calibrate fusion on validation (fusion_cal / threshold_sel) before test evaluation."
        )

    # Load pre-calibrated fusion models (never calibrate on test)
    ensembles: Dict[str, UnifiedLateFusionEnsemble] = {}
    for method in FUSION_METHODS:
        pkl_path = os.path.join(cal_dir, f"fusion_{method}.pkl")
        if os.path.isfile(pkl_path):
            ens = UnifiedLateFusionEnsemble.load(pkl_path)
            if ens.frozen_threshold is None:
                raise ValueError(f"Fusion model '{pkl_path}' has no frozen validation threshold.")
            ensembles[method] = ens

    if not ensembles:
        raise FileNotFoundError(
            f"No calibrated fusion_*.pkl artifacts found in '{cal_dir}'."
        )
    if primary_method not in ensembles:
        primary_method = next(iter(ensembles.keys()))

    ind_thresholds = {
        "forensic": _load_frozen_individual_threshold(forensic_exp_dir, "forensic"),
        "rgb": _load_frozen_individual_threshold(rgb_exp_dir, "rgb"),
        "ae": _load_frozen_individual_threshold(ae_exp_dir, "ae"),
    }

    out_dir = os.path.join(resolve_repo_path(output_root), run_name)
    check_disk_space(out_dir, min_free_gb=guard.policy.min_free_disk_gb)
    prepare_evaluation_dir(out_dir, overwrite=overwrite)
    check_writable_dir(out_dir)

    print(f"[FUSION TEST] Run={run_name} | methods={list(ensembles.keys())} | primary={primary_method}")

    f_df = _load_or_predict_test(
        forensic_test_pred_path, "forensic", forensic_exp_dir, "cpu", batch_size, 0, max_samples
    )
    r_df = _load_or_predict_test(
        rgb_test_pred_path, "rgb", rgb_exp_dir, str(resolved_dev), batch_size, num_workers, max_samples
    )
    a_df = _load_or_predict_test(
        ae_test_pred_path, "ae", ae_exp_dir, str(resolved_dev), batch_size, num_workers, max_samples
    )

    aligned_df = align_pipeline_predictions(f_df, r_df, a_df)
    if set(aligned_df["split"].astype(str).unique()) != {"test"}:
        raise ValueError("Late-fusion test evaluation requires split == 'test'.")

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    systems: Dict[str, Any] = {}
    for name, col in (("forensic", "score_forensic"), ("rgb", "score_rgb"), ("ae", "score_ae")):
        systems[name] = _evaluate_system(
            aligned_df,
            aligned_df[col].to_numpy(dtype=np.float64),
            ind_thresholds[name],
            name,
            "test",
            plots_dir=plots_dir,
        )

    fusion_scores_by_method: Dict[str, np.ndarray] = {}
    for method, ens in ensembles.items():
        scores = ens.predict_proba(aligned_df)
        fusion_scores_by_method[method] = scores
        systems[method] = _evaluate_system(
            aligned_df,
            scores,
            float(ens.frozen_threshold),
            method,
            "test",
            plots_dir=plots_dir,
        )

    comp = compute_complementarity_analysis(aligned_df, ind_thresholds)
    primary_ens = ensembles[primary_method]
    primary_scores = fusion_scores_by_method[primary_method]

    primary_pred_df = pd.DataFrame(
        {
            "sample_idx": aligned_df["sample_idx"].to_numpy(dtype=np.int64),
            "image_id": aligned_df["image_id"].astype(str).to_numpy(),
            "split": np.full(len(aligned_df), "test", dtype=object),
            "label_a": aligned_df["label_a"].to_numpy(dtype=np.int64),
            "label_b": aligned_df["label_b"].to_numpy(dtype=np.int64),
            "generator_name": aligned_df["generator_name"].astype(str).to_numpy(),
            "raw_score": np.asarray(primary_scores, dtype=np.float64),
        }
    )[list(PREDICTION_COLUMNS)]

    result = save_standard_test_outputs(
        out_dir=out_dir,
        experiment_id=run_name,
        pipeline="fusion",
        pred_df=primary_pred_df,
        frozen_threshold=float(primary_ens.frozen_threshold),
        checkpoint_identity={
            "forensic_exp_dir": resolve_repo_path(forensic_exp_dir),
            "rgb_exp_dir": resolve_repo_path(rgb_exp_dir),
            "ae_exp_dir": resolve_repo_path(ae_exp_dir),
            "fusion_cal_dir": cal_dir,
            "primary_method": primary_method,
            "available_methods": list(ensembles.keys()),
        },
        config_dict={
            "primary_method": primary_method,
            "individual_thresholds": ind_thresholds,
            "fusion_thresholds": {m: float(e.frozen_threshold) for m, e in ensembles.items()},
        },
        seed=42,
        split="test",
        extra_sections={
            "systems": systems,
            "complementarity": comp,
            "resource_snapshot": guard.snapshot(device=resolved_dev),
        },
    )

    fusion_summary_json = os.path.join(out_dir, "fusion_test_results.json")
    atomic_write_json(
        {
            "split": "test",
            "calibration_method": primary_ens.calibrator.method,
            "systems": systems,
            "complementarity": comp,
        },
        fusion_summary_json,
    )
    generate_fusion_markdown_report(
        fusion_summary_json, out_path=os.path.join(out_dir, "report.md")
    )

    MemoryGuard.release(resolved_dev)
    print(
        f"[FUSION TEST DONE] Primary={primary_method} ROC-AUC={result['metrics']['roc_auc']:.4f} | "
        f"BalAcc={result['metrics']['balanced_accuracy']:.4f} | Saved to: {out_dir}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Late-Fusion Test Evaluation Runner.")
    parser.add_argument("--run-name", type=str, default=RUN_NAME)
    parser.add_argument("--forensic-dir", type=str, default=FORENSIC_EXP_DIR)
    parser.add_argument("--rgb-dir", type=str, default=RGB_EXP_DIR)
    parser.add_argument("--ae-dir", type=str, default=AE_EXP_DIR)
    parser.add_argument("--fusion-cal-dir", type=str, default=FUSION_CAL_DIR)
    parser.add_argument("--primary-method", type=str, default=PRIMARY_FUSION_METHOD)
    parser.add_argument("--output-root", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_EXISTING)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--threads", type=int, default=MAX_CPU_THREADS)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    run_fusion_test_evaluation(
        run_name=args.run_name,
        forensic_exp_dir=args.forensic_dir,
        rgb_exp_dir=args.rgb_dir,
        ae_exp_dir=args.ae_dir,
        fusion_cal_dir=args.fusion_cal_dir,
        primary_method=args.primary_method,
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
