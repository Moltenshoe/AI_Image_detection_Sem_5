"""Reliable, Resource-Safe Multi-Experiment Training Runner for Forensics Pipeline.

Executes registered Forensics experiments sequentially on CPU with:
- Conservative thread limits (default 4 threads) and single-experiment memory lifecycle
- Strict train-only mRMR feature selection and validation/test isolation
- Reproducible nested stratified training subsets (25%, 50%, 75%, 100%)
- Atomic checkpointing, experiment state tracking, and safe resumption
- Block 4 compatibility (validation_results.json + validation_predictions.parquet)
"""

from __future__ import annotations

import argparse
import gc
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

# Enforce conservative thread limits before heavy numerical imports when unset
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
import psutil
import torch
from torch.utils.data import TensorDataset

from src.data.split_dataset import (
    SUPPORTED_TRAIN_FRACTIONS,
    SplitImageDataset,
    build_stratified_subset_indices,
    create_dataloader,
)
from src.evaluation.evaluator import ModelEvaluator
from src.experiments.config import ExperimentConfig
from src.experiments.registry import ExperimentRegistry, build_default_registry
from src.forensics.branch_f.analysis.redundancy import FeatureRedundancyAnalyzer
from src.forensics.branch_f.analysis.relevance import FeatureRelevanceAnalyzer
from src.forensics.branch_f.registry import FeatureRegistry
from src.forensics.branch_f.selection.mrmr import MRMRFeatureSelector
from src.forensics.dataset import ForensicDataset
from src.forensics.pipeline import ForensicPipeline
from src.fusion.late_fusion import get_fusion_validation_partitions
from src.training.forensic_features import (
    CANONICAL_FORENSIC_BRANCHES,
    load_or_extract_forensic_split,
    resolve_forensic_feature_names,
)
from src.training.feature_pca import (
    PCAFitSpec,
    load_or_fit_pca,
    load_transformed_split,
    save_transformed_split,
)
from src.training.models import TinyMLP, build_model
from src.training.resource_safety import (
    PREDICTION_COLUMNS,
    REPO_ROOT,
    MemoryGuard,
    ResourceLimitError,
    ResourceSafetyPolicy,
    atomic_write_json,
    atomic_write_parquet,
    check_disk_space,
    check_python_dependencies,
    check_writable_dir,
    configure_cpu_threads,
    resolve_repo_path,
    validate_prediction_dataframe,
)
from src.training.trainer import PyTorchTrainer, TabularForensicTrainer

# ==============================================================================
# USER CONFIGURATION (VS Code "Run Python File" One-Click Defaults)
# ==============================================================================
RUN_MODE: str = "all"  # Options: "all", "group", "selected"
SELECTED_GROUP: Optional[str] = None  # Used when RUN_MODE == "group"
SELECTED_EXPERIMENT_IDS: Optional[List[str]] = None  # Used when RUN_MODE == "selected"
RESUME_BY_DEFAULT: bool = True  # Safely skip verified completed experiments & resume incomplete
OVERWRITE_COMPLETED: bool = False  # Never overwrite completed runs unless explicitly True

DEVICE: str = "cpu"  # Forensics tabular models run on CPU
MAX_CPU_THREADS: int = 4
MIN_AVAILABLE_RAM_GB: float = 4.0
MAX_PROCESS_RAM_GB: float = 8.0
MIN_FREE_DISK_GB: float = 2.0

DATASET_DIR: str = "data/forensic_dataset"
OUTPUT_ROOT: str = "outputs/experiments"
FEATURE_CACHE_DIR: str = "outputs/feature_cache"
# ==============================================================================

DEFAULT_THREADS: int = MAX_CPU_THREADS
REQUIRED_FORENSIC_PACKAGES: Tuple[str, ...] = (
    "lightgbm",
    "xgboost",
    "catboost",
    "sklearn",
    "numpy",
    "pandas",
    "scipy",
    "psutil",
)
SUPPORTED_FORENSIC_MODELS: Tuple[str, ...] = (
    # "lightgbm" removed from future runs (Phase 2, 2026-12-06). Historical
    # LightGBM checkpoints remain loadable for inspection via the evaluator /
    # test runner (LightGBMClassifierWrapper is preserved for unpickling).
    "xgboost",
    "catboost",
    "logistic_regression",
    "tiny_mlp",
)
TABULAR_CPU_MODELS: Tuple[str, ...] = (
    "lightgbm",
    "xgboost",
    "catboost",
    "logistic_regression",
)


def _atomic_write_json(data: Any, path: str) -> None:
    atomic_write_json(data, path)


def _atomic_write_parquet(df: pd.DataFrame, path: str) -> None:
    atomic_write_parquet(df, path)


def _get_ram_mb() -> float:
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024.0 ** 2), 2)


def _configure_threads(threads: int) -> None:
    configure_cpu_threads(threads)


def preflight_forensics(
    dataset_dir: str = DATASET_DIR,
    output_root: str = OUTPUT_ROOT,
    cache_dir: Optional[str] = FEATURE_CACHE_DIR,
    policy: Optional[ResourceSafetyPolicy] = None,
) -> Dict[str, Any]:
    """Verify all required packages, datasets, disk space, permissions, and RAM before training."""
    pol = policy or ResourceSafetyPolicy(
        min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
        max_process_ram_gb=MAX_PROCESS_RAM_GB,
        min_free_disk_gb=MIN_FREE_DISK_GB,
        max_cpu_threads=MAX_CPU_THREADS,
    )
    versions = check_python_dependencies(REQUIRED_FORENSIC_PACKAGES)

    ds_dir = resolve_repo_path(dataset_dir)
    out_dir = resolve_repo_path(output_root)
    raw_dir = resolve_repo_path("data/defactify/data")

    for req_file in ("features.parquet", "dataset_manifest.csv", "dataset_metadata.json"):
        fp = os.path.join(ds_dir, req_file)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Missing required Forensics dataset artifact: {fp}")

    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Missing raw Defactify data directory: {raw_dir}")

    free_gb = check_disk_space(out_dir, min_free_gb=pol.min_free_disk_gb)
    check_writable_dir(out_dir)
    if cache_dir is not None:
        check_writable_dir(resolve_repo_path(cache_dir))

    guard = MemoryGuard(pol)
    ram_snap = guard.check_ram(stage="forensics_preflight")

    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None

    return {
        "pipeline": "forensic",
        "device": "cpu",
        "cuda_available": cuda_avail,
        "detected_gpu": gpu_name,
        "cpu_threads": pol.max_cpu_threads,
        "free_disk_gb": free_gb,
        "ram": ram_snap,
        "package_versions": versions,
    }
    torch.set_num_threads(n)


def _setup_experiment_logger(log_path: str, experiment_id: str) -> logging.Logger:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    logger = logging.getLogger(f"forensics.train_run.{experiment_id}")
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


def _hash_sample_identities(meta_df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    idxs = meta_df["sample_idx"].to_numpy(dtype=np.int64)
    ids = meta_df["image_id"].astype(str).tolist()
    for s_idx, img_id in zip(idxs, ids):
        h.update(f"{int(s_idx)}:{img_id}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def resolve_candidate_features(
    feature_representation: Dict[str, Any],
    registry: Optional[FeatureRegistry] = None,
) -> Tuple[List[str], Optional[int], str]:
    """Resolve candidate feature names and optional budget from feature_representation.

    Returns:
        (candidate_feature_names, requested_budget, representation_label)
    """
    reg = registry or FeatureRegistry()
    all_names = reg.feature_names
    by_name = {e.name: e for e in reg.entries}

    budget_raw = feature_representation.get("budget")
    requested_budget: Optional[int] = int(budget_raw) if budget_raw is not None else None

    if "feature_names" in feature_representation and feature_representation["feature_names"] is not None:
        names = list(feature_representation["feature_names"])
        if not names:
            raise ValueError("feature_representation['feature_names'] cannot be empty.")
        for n in names:
            if n not in by_name:
                raise KeyError(f"Unknown forensic feature '{n}'.")
        rep_label = f"explicit_{len(names)}"
    elif "branches" in feature_representation and feature_representation["branches"] is not None:
        branches = list(feature_representation["branches"])
        if not branches:
            raise ValueError("feature_representation['branches'] cannot be empty.")
        unknown = [b for b in branches if b not in CANONICAL_FORENSIC_BRANCHES]
        if unknown:
            raise ValueError(
                f"Unknown forensic branch(es) {unknown}. "
                f"Canonical branches: {CANONICAL_FORENSIC_BRANCHES}."
            )
        branch_set = set(branches)
        names = [e.name for e in reg.entries if e.branch in branch_set]
        rep_label = "+".join(branches)
    else:
        names = list(all_names)
        rep_label = "Full_111"

    if requested_budget is not None:
        if requested_budget <= 0:
            raise ValueError(f"Feature budget must be > 0, got {requested_budget}.")
        if requested_budget > len(names):
            raise ValueError(
                f"Requested feature budget ({requested_budget}) exceeds available features "
                f"({len(names)}) for representation '{rep_label}'."
            )

    return names, requested_budget, rep_label


def validate_forensic_experiment_config(
    config: ExperimentConfig,
    device: str = "cpu",
    dataset_dir: str = ForensicDataset.DEFAULT_DATASET_DIR,
) -> Dict[str, Any]:
    """Validate configuration, feature compatibility, budget, and device constraints."""
    if config.pipeline != "forensic":
        raise ValueError(
            f"Forensics runner only accepts pipeline='forensic', got '{config.pipeline}'."
        )
    if config.model_architecture not in SUPPORTED_FORENSIC_MODELS:
        raise ValueError(
            f"Unsupported forensic model_architecture '{config.model_architecture}'. "
            f"Supported: {SUPPORTED_FORENSIC_MODELS}."
        )
    if float(config.train_fraction) not in SUPPORTED_TRAIN_FRACTIONS:
        raise ValueError(
            f"Unsupported train_fraction={config.train_fraction}. "
            f"Supported: {SUPPORTED_TRAIN_FRACTIONS}."
        )
    if config.model_architecture in TABULAR_CPU_MODELS and device.lower() != "cpu":
        raise ValueError(
            f"Forensics tabular model '{config.model_architecture}' must run on CPU "
            f"(got device='{device}')."
        )

    candidate_names, budget, rep_label = resolve_candidate_features(
        config.feature_representation
    )

    if config.resolution == 256:
        features_parquet = os.path.join(dataset_dir, "features.parquet")
        if not os.path.isfile(features_parquet):
            raise FileNotFoundError(
                f"Materialized forensic training dataset not found: {features_parquet}"
            )

    return {
        "candidate_feature_names": candidate_names,
        "candidate_count": len(candidate_names),
        "requested_budget": budget,
        "effective_feature_count": budget if budget is not None else len(candidate_names),
        "representation_label": rep_label,
    }


def validate_no_split_contamination(
    meta_train: pd.DataFrame,
    meta_val: pd.DataFrame,
) -> None:
    """Strictly verify train and validation isolation with zero test contamination."""
    tr_splits = set(meta_train["split"].astype(str).unique())
    va_splits = set(meta_val["split"].astype(str).unique())
    if tr_splits != {"train"}:
        raise ValueError(f"Training metadata contains non-train split(s): {tr_splits}")
    if va_splits != {"validation"}:
        raise ValueError(f"Validation metadata contains non-validation split(s): {va_splits}")
    if "test" in tr_splits or "test" in va_splits:
        raise ValueError("Test split contamination detected during training/validation!")

    tr_ids = set(meta_train["image_id"].astype(str))
    va_ids = set(meta_val["image_id"].astype(str))
    overlap = tr_ids.intersection(va_ids)
    if overlap:
        raise ValueError(
            f"Train/validation image_id overlap detected ({len(overlap)} shared IDs)."
        )


def validate_feature_matrices(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: Sequence[str],
) -> None:
    """Validate shapes, dtypes, class balance, and absence of NaN/Inf before training."""
    from src.data.pixel_input_contract import assert_pixel_only_feature_names

    assert_pixel_only_feature_names(feature_names, context="forensic training feature matrix")
    for name, X, y in (("train", X_train, y_train), ("validation", X_val, y_val)):
        if X.ndim != 2:
            raise ValueError(f"{name} feature matrix must be 2D, got shape {X.shape}.")
        if len(X) == 0:
            raise ValueError(f"{name} feature matrix is empty.")
        if X.shape[0] != len(y):
            raise ValueError(
                f"{name} sample count mismatch: X has {X.shape[0]}, y has {len(y)}."
            )
        if X.shape[1] != len(feature_names):
            raise ValueError(
                f"{name} feature count mismatch: X has {X.shape[1]}, expected {len(feature_names)}."
            )
        if not np.all(np.isfinite(X)):
            bad_cols = [
                feature_names[j]
                for j in range(X.shape[1])
                if not np.all(np.isfinite(X[:, j]))
            ]
            raise ValueError(
                f"Non-finite (NaN/Inf) values detected in {name} features: {bad_cols[:10]}"
            )
        uniq = set(np.unique(y).tolist())
        if not uniq.issubset({0, 1}):
            raise ValueError(f"{name} labels must be binary {{0, 1}}, got {uniq}.")
        if len(uniq) < 2:
            raise ValueError(f"{name} labels must contain both classes (0 and 1), got {uniq}.")


def select_features_train_only(
    X_train: np.ndarray,
    y_train: np.ndarray,
    candidate_names: Sequence[str],
    budget: Optional[int],
    train_fraction: float,
    rep_label: str,
    seed: int = 42,
    dataset_dir: str = ForensicDataset.DEFAULT_DATASET_DIR,
) -> Tuple[List[str], List[int], Dict[str, Any]]:
    """Select features strictly on training data using Branch F mRMR when needed."""
    cand_list = list(candidate_names)
    if budget is None or budget == len(cand_list):
        return (
            cand_list,
            list(range(len(cand_list))),
            {
                "method": "full_representation",
                "fit_split": "train",
                "train_samples_used": int(len(y_train)),
                "candidate_count": len(cand_list),
                "selected_count": len(cand_list),
                "representation": rep_label,
                "selected_features": cand_list,
            },
        )

    if budget <= 0 or budget > len(cand_list):
        raise ValueError(
            f"Invalid budget={budget} for {len(cand_list)} candidate features."
        )

    # Reuse precomputed Branch F mRMR manifest if full 111 pool at 100% train fraction
    manifest_path = os.path.join(
        dataset_dir, "selected", f"selected_features_{budget}.json"
    )
    if (
        rep_label == "Full_111"
        and float(train_fraction) == 1.0
        and len(y_train) == 42000
        and os.path.isfile(manifest_path)
    ):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        selected = list(manifest["features"])
        name_to_idx = {n: i for i, n in enumerate(cand_list)}
        col_idxs = [name_to_idx[n] for n in selected]
        return (
            selected,
            col_idxs,
            {
                "method": "branch_f_precomputed_mrmr",
                "fit_split": "train",
                "manifest_path": manifest_path,
                "train_samples_used": int(len(y_train)),
                "candidate_count": len(cand_list),
                "selected_count": len(selected),
                "representation": rep_label,
                "selected_features": selected,
            },
        )

    # Fit mRMR strictly on (X_train, y_train)
    reg = FeatureRegistry()
    branch_map = {e.name: e.branch for e in reg.entries}

    rel_analyzer = FeatureRelevanceAnalyzer(random_state=int(seed))
    mi_scores = rel_analyzer.compute_mutual_information(X_train, y_train)

    red_analyzer = FeatureRedundancyAnalyzer()
    _, spearman_df = red_analyzer.compute_correlation_matrices(X_train, cand_list)

    selector = MRMRFeatureSelector(
        relevance_method="mutual_info",
        redundancy_method="spearman",
        branch_map=branch_map,
    )
    ranked = selector.fit_ranking(
        relevance_scores=mi_scores,
        correlation_matrix=spearman_df.to_numpy(dtype=np.float64),
        feature_names=cand_list,
    )
    selected_records = ranked[:budget]
    selected = [r.name for r in selected_records]
    name_to_idx = {n: i for i, n in enumerate(cand_list)}
    col_idxs = [name_to_idx[n] for n in selected]

    return (
        selected,
        col_idxs,
        {
            "method": "mrmr_train_only",
            "fit_split": "train",
            "relevance_method": "mutual_info",
            "redundancy_method": "spearman",
            "seed": int(seed),
            "train_samples_used": int(len(y_train)),
            "candidate_count": len(cand_list),
            "selected_count": len(selected),
            "representation": rep_label,
            "selected_features": selected,
            "top_rankings": [
                {
                    "rank": r.rank,
                    "name": r.name,
                    "branch": r.branch,
                    "relevance_score": r.relevance_score,
                    "redundancy_score": r.redundancy_score,
                    "mrmr_score": r.mrmr_score,
                }
                for r in selected_records
            ],
        },
    )


def _load_canonical_validation_all111(
    cache_dir: Optional[str],
    resolution: int,
    max_val_samples: Optional[int],
    config: ExperimentConfig,
    candidate_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load validation features, using a shared 111-feature cache at 256x256 when full."""
    if resolution == 256 and max_val_samples is None and cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        full_npz = os.path.join(cache_dir, "forensic_validation_r256_all111.npz")
        full_json = os.path.join(cache_dir, "forensic_validation_r256_all111.json")
        reg = FeatureRegistry()
        all_111 = reg.feature_names
        # TRUE column order of this cache. It is created via load_or_extract_forensic_split
        # with {"budget": 111}, i.e. resolve_forensic_feature_names({"budget": 111}) =
        # selected_features_111.json order. Legacy cache JSONs mislabel the column order
        # as registry order, so readers must map names through the true order (newer
        # JSONs record it explicitly as "column_features").
        cache_col_order = resolve_forensic_feature_names({"budget": 111})

        if os.path.isfile(full_npz) and os.path.isfile(full_json):
            with open(full_json, "r", encoding="utf-8") as f:
                c_meta = json.load(f)
            if c_meta.get("split") == "validation":
                order = list(c_meta.get("column_features") or cache_col_order)
                name_to_idx = {n: i for i, n in enumerate(order)}
                if all(n in name_to_idx for n in candidate_names):
                    loaded = np.load(full_npz, allow_pickle=False)
                    if loaded["X"].shape[1] == len(order):
                        col_idxs = [name_to_idx[n] for n in candidate_names]
                        X_val = loaded["X"][:, col_idxs].astype(np.float32)
                        y_val = loaded["y"].astype(np.int64)
                        meta_df = pd.DataFrame(
                            {
                                "sample_idx": loaded["sample_idx"],
                                "image_id": loaded["image_id"],
                                "label_a": loaded["label_a"],
                                "label_b": loaded["label_b"],
                                "generator_name": loaded["generator_name"],
                                "split": "validation",
                            }
                        )
                        return X_val, y_val, meta_df

        # Extract all 111 once and store shared cache atomically
        full_cfg = ExperimentConfig(
            experiment_id="shared_val_111_cache",
            pipeline="forensic",
            resolution=256,
            train_fraction=1.0,
            feature_representation={"budget": 111},
            model_architecture="lightgbm",
        )
        X_all, y_all, meta_df, _ = load_or_extract_forensic_split(
            "validation", full_cfg, cache_dir=None, max_samples=None
        )
        tmp_npz = f"{full_npz}.tmp.npz"
        np.savez_compressed(
            tmp_npz,
            X=X_all,
            y=y_all,
            sample_idx=meta_df["sample_idx"].to_numpy(dtype=np.int64),
            image_id=meta_df["image_id"].to_numpy(dtype=str),
            label_a=meta_df["label_a"].to_numpy(dtype=np.int64),
            label_b=meta_df["label_b"].to_numpy(dtype=np.int64),
            generator_name=meta_df["generator_name"].to_numpy(dtype=str),
        )
        os.replace(tmp_npz, full_npz)
        _atomic_write_json(
            {
                "split": "validation",
                "resolution": 256,
                "feature_names": all_111,
                "column_features": list(cache_col_order),
                "num_samples": int(len(y_all)),
            },
            full_json,
        )
        name_to_idx = {n: i for i, n in enumerate(cache_col_order)}
        col_idxs = [name_to_idx[n] for n in candidate_names]
        return X_all[:, col_idxs].astype(np.float32), y_all, meta_df

    # Fallback (partial max_val_samples or non-256 resolution)
    cand_cfg = ExperimentConfig.from_dict(config.to_dict())
    cand_cfg.feature_representation = {"feature_names": list(candidate_names)}
    X_val, y_val, meta_df, _ = load_or_extract_forensic_split(
        "validation", cand_cfg, cache_dir=cache_dir, max_samples=max_val_samples
    )
    return X_val, y_val, meta_df


def _load_train_candidate_split(
    config: ExperimentConfig,
    candidate_names: Sequence[str],
    dataset_dir: str,
    cache_dir: Optional[str],
    max_train_samples: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load training candidate features without unnecessary image tensor loading."""
    cand_cfg = ExperimentConfig.from_dict(config.to_dict())
    cand_cfg.feature_representation = {"feature_names": list(candidate_names)}
    X_tr, y_tr, meta_tr, _ = load_or_extract_forensic_split(
        "train",
        cand_cfg,
        cache_dir=cache_dir,
        dataset_dir=dataset_dir,
        max_samples=max_train_samples,
    )
    return X_tr, y_tr, meta_tr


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

    required_files = (
        os.path.join(exp_dir, "config.json"),
        os.path.join(exp_dir, "checkpoints", "best_checkpoint.pt"),
        os.path.join(exp_dir, "training_history.json"),
        os.path.join(exp_dir, "selected_features.json"),
        os.path.join(exp_dir, "feature_selection_metadata.json"),
        os.path.join(exp_dir, "validation_results.json"),
        os.path.join(exp_dir, "validation_predictions.parquet"),
    )
    if not all(os.path.isfile(p) for p in required_files):
        return False

    if expected_config is not None:
        saved_cfg = ExperimentConfig.load(os.path.join(exp_dir, "config.json"))
        if saved_cfg.checkpoint_compatibility_key() != expected_config.checkpoint_compatibility_key():
            raise ValueError(
                f"Completed experiment at '{exp_dir}' has incompatible config "
                f"(saved key={saved_cfg.checkpoint_compatibility_key()}, "
                f"expected={expected_config.checkpoint_compatibility_key()}). "
                "Refusing to reuse stale result."
            )
        if float(saved_cfg.train_fraction) != float(expected_config.train_fraction) or int(saved_cfg.seed) != int(expected_config.seed):
            raise ValueError(
                f"Completed experiment at '{exp_dir}' has mismatched train_fraction/seed "
                f"(saved={saved_cfg.train_fraction}/{saved_cfg.seed}, "
                f"expected={expected_config.train_fraction}/{expected_config.seed})."
            )
    return True


def _enforce_cpu_model_params(config: ExperimentConfig, threads: int) -> ExperimentConfig:
    cfg = ExperimentConfig.from_dict(config.to_dict())
    params = dict(cfg.model_params)
    if cfg.model_architecture == "lightgbm":
        params["n_jobs"] = int(threads)
        params["device"] = "cpu"
    elif cfg.model_architecture == "xgboost":
        params["n_jobs"] = int(threads)
        params["device"] = "cpu"
        params["tree_method"] = "hist"
    elif cfg.model_architecture == "catboost":
        params["thread_count"] = int(threads)
        params["task_type"] = "CPU"
    cfg.model_params = params
    return cfg


def _get_environment_info(threads: int, device: str) -> Dict[str, Any]:
    versions: Dict[str, Optional[str]] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
    }
    for pkg in ("lightgbm", "xgboost", "catboost", "sklearn"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[pkg] = None
    return {
        "device": device,
        "cpu_threads": int(threads),
        "versions": versions,
    }


def run_forensic_experiment(
    config: ExperimentConfig,
    resume: bool = False,
    overwrite: bool = False,
    device: str = "cpu",
    threads: int = DEFAULT_THREADS,
    dataset_dir: str = DATASET_DIR,
    feature_cache_dir: Optional[str] = FEATURE_CACHE_DIR,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> Dict[str, Any]:
    """Execute a single Forensics experiment end-to-end (train + validation only)."""
    _configure_threads(threads)
    guard = memory_guard or MemoryGuard(
        ResourceSafetyPolicy(
            min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
            max_process_ram_gb=MAX_PROCESS_RAM_GB,
            max_cpu_threads=threads,
        )
    )
    guard.check_ram(stage=f"before_{config.experiment_id}")

    ds_dir_resolved = resolve_repo_path(dataset_dir)
    cache_dir_resolved = resolve_repo_path(feature_cache_dir) if feature_cache_dir is not None else None

    cfg = _enforce_cpu_model_params(config, threads=threads)
    cfg.output_dir = resolve_repo_path(cfg.output_dir)
    cfg.checkpoint_dir = resolve_repo_path(cfg.checkpoint_dir)
    val_info = validate_forensic_experiment_config(
        cfg, device=device, dataset_dir=ds_dir_resolved
    )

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
            f"Completed experiment already exists at '{exp_dir}'. "
            "Pass --resume to skip completed experiments or --overwrite to re-run."
        )

    logger = _setup_experiment_logger(log_path, cfg.experiment_id)
    ram_start = _get_ram_mb()
    t0 = time.perf_counter()
    env_info = _get_environment_info(threads=threads, device=device)

    X_tr = y_tr = meta_tr = None
    X_va = y_va = meta_va = None
    model = trainer = evaluator = None

    try:
        logger.info(
            "Starting Forensics experiment '%s' | arch=%s | rep=%s | budget=%s | frac=%.2f | seed=%d | RAM=%.1f MB",
            cfg.experiment_id,
            cfg.model_architecture,
            val_info["representation_label"],
            val_info["requested_budget"],
            cfg.train_fraction,
            cfg.seed,
            ram_start,
        )

        # Save initial running state
        _atomic_write_json(
            {
                "experiment_id": cfg.experiment_id,
                "status": "running",
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "environment": env_info,
                "ram_start_mb": ram_start,
            },
            meta_path,
        )

        candidate_names: List[str] = val_info["candidate_feature_names"]
        budget: Optional[int] = val_info["requested_budget"]
        rep_label: str = val_info["representation_label"]

        # 1. Load train candidate features & validation candidate features
        X_tr, y_tr, meta_tr = _load_train_candidate_split(
            cfg,
            candidate_names=candidate_names,
            dataset_dir=ds_dir_resolved,
            cache_dir=cache_dir_resolved,
            max_train_samples=max_train_samples,
        )
        X_va, y_va, meta_va = _load_canonical_validation_all111(
            cache_dir=cache_dir_resolved,
            resolution=cfg.resolution,
            max_val_samples=max_val_samples,
            config=cfg,
            candidate_names=candidate_names,
        )

        # 2. Verify zero train/validation/test contamination
        validate_no_split_contamination(meta_tr, meta_va)

        # 3. Train-only feature transform (never touches validation/test for fitting):
        #    - PCA mode (Phase 2): scaler+PCA fit on TRAIN only; validation is only
        #      transformed with the fitted objects.
        #    - Default: Branch F train-only mRMR selection.
        pca_transform_meta: Optional[Dict[str, Any]] = None
        pca_spec_dict = cfg.feature_representation.get("pca")
        if pca_spec_dict:
            pca_spec = PCAFitSpec(
                feature_names=list(candidate_names),
                n_components=int(pca_spec_dict["n_components"]),
                scaler=str(pca_spec_dict.get("scaler", "standard")),
                seed=cfg.seed,
                train_fraction=cfg.train_fraction,
                resolution=cfg.resolution,
                dataset_version=cfg.dataset_version,
                preprocessing_version=cfg.preprocessing_version,
            )
            transformer, pca_from_cache = load_or_fit_pca(X_tr, pca_spec, cache_dir_resolved)
            tr_sidx = meta_tr["sample_idx"].to_numpy(dtype=np.int64)
            va_sidx = meta_va["sample_idx"].to_numpy(dtype=np.int64)

            def _tx(split_name: str, X_m: np.ndarray, y_m: np.ndarray, sidx: np.ndarray) -> np.ndarray:
                cached = (
                    load_transformed_split(cache_dir_resolved, pca_spec, split_name, sidx)
                    if cache_dir_resolved is not None
                    else None
                )
                if cached is not None:
                    X_c, y_c = cached
                    if not np.array_equal(y_c, np.asarray(y_m, dtype=np.int64)):
                        raise RuntimeError(
                            f"Transformed '{split_name}' cache labels disagree with source labels; "
                            "refusing to reuse the cache."
                        )
                    return X_c
                X_t = transformer.transform(X_m)
                save_transformed_split(cache_dir_resolved, pca_spec, split_name, X_t, y_m, sidx)
                return X_t

            X_tr = _tx("train", X_tr, y_tr, tr_sidx)
            X_va = _tx("validation", X_va, y_va, va_sidx)
            selected_names = transformer.component_names
            col_idxs = list(range(len(selected_names)))
            pca_transform_meta = {
                **transformer.metadata(),
                "loaded_from_cache": bool(pca_from_cache),
            }
            fs_meta = {
                "method": "pca_train_only",
                "fit_split": "train",
                "train_samples_used": int(len(y_tr)),
                "candidate_count": len(candidate_names),
                "selected_count": len(selected_names),
                "representation": rep_label,
                "selected_features": selected_names,
                "source_feature_names": list(candidate_names),
                "pca": pca_transform_meta,
            }
        else:
            selected_names, col_idxs, fs_meta = select_features_train_only(
                X_train=X_tr,
                y_train=y_tr,
                candidate_names=candidate_names,
                budget=budget,
                train_fraction=cfg.train_fraction,
                rep_label=rep_label,
                seed=cfg.seed,
                dataset_dir=ds_dir_resolved,
            )
            if len(col_idxs) != len(candidate_names):
                X_tr = np.ascontiguousarray(X_tr[:, col_idxs], dtype=np.float32)
                X_va = np.ascontiguousarray(X_va[:, col_idxs], dtype=np.float32)

        # 4. Validate finite feature matrices & binary labels
        validate_feature_matrices(X_tr, y_tr, X_va, y_va, selected_names)

        # Update config with resolved feature names if needed and save selection artifacts
        cfg.save(os.path.join(exp_dir, "config.json"))
        _atomic_write_json(
            {
                "experiment_id": cfg.experiment_id,
                "feature_count": len(selected_names),
                "features": selected_names,
            },
            os.path.join(exp_dir, "selected_features.json"),
        )
        _atomic_write_json(fs_meta, os.path.join(exp_dir, "feature_selection_metadata.json"))

        train_real_count = int(np.sum(y_tr == 0))
        train_ai_count = int(np.sum(y_tr == 1))
        val_real_count = int(np.sum(y_va == 0))
        val_ai_count = int(np.sum(y_va == 1))
        train_id_hash = _hash_sample_identities(meta_tr)
        val_id_hash = _hash_sample_identities(meta_va)

        logger.info(
            "Data verified: train=%d (real=%d, ai=%d) | val=%d (real=%d, ai=%d) | features=%d | RAM=%.1f MB",
            len(y_tr),
            train_real_count,
            train_ai_count,
            len(y_va),
            val_real_count,
            val_ai_count,
            len(selected_names),
            _get_ram_mb(),
        )

        # 5. Reconcile validation partition with project-wide 3-way split (3,600 / 2,700 / 2,700)
        val_protocol_mode = "full_validation"
        X_va_es, y_va_es = X_va, y_va
        thr_sel_ids: Optional[List[int]] = None
        if len(y_va) == 9000 and max_val_samples is None:
            val_parts = get_fusion_validation_partitions(seed=cfg.seed)
            es_set = set(val_parts["ae_val"])
            thr_set = set(val_parts["threshold_sel"])
            va_sidxs = meta_va["sample_idx"].to_numpy(dtype=np.int64)
            es_mask = np.array([int(s) in es_set for s in va_sidxs], dtype=bool)
            thr_sel_ids = sorted(thr_set)
            X_va_es = np.ascontiguousarray(X_va[es_mask], dtype=np.float32)
            y_va_es = y_va[es_mask]
            val_protocol_mode = "three_way_3600_2700_2700"

        # 6. Build model & train on CPU
        model = build_model(cfg, input_dim=len(selected_names))
        extra_meta = {
            "feature_names": selected_names,
            "representation": rep_label,
            "train_sample_count": int(len(y_tr)),
            "train_identity_hash": train_id_hash,
            "validation_partition_mode": val_protocol_mode,
        }
        if pca_transform_meta is not None:
            extra_meta["source_feature_names"] = list(candidate_names)
            extra_meta["pca_transform"] = pca_transform_meta

        if cfg.model_architecture == "tiny_mlp":
            mean = X_tr.mean(axis=0)
            std = X_tr.std(axis=0)
            assert isinstance(model, TinyMLP)
            model.set_normalization(mean, std)
            tr_ds = TensorDataset(
                torch.from_numpy(np.array(X_tr, dtype=np.float32, copy=True)),
                torch.from_numpy(np.array(y_tr, dtype=np.int64, copy=True)),
            )
            va_ds = TensorDataset(
                torch.from_numpy(np.array(X_va_es, dtype=np.float32, copy=True)),
                torch.from_numpy(np.array(y_va_es, dtype=np.int64, copy=True)),
            )
            tr_loader = create_dataloader(
                tr_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, seed=cfg.seed
            )
            va_loader = create_dataloader(
                va_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, seed=cfg.seed
            )
            trainer = PyTorchTrainer(model, cfg, device="cpu", extra_metadata=extra_meta, memory_guard=guard)
            train_summary = trainer.fit(tr_loader, va_loader, resume=resume)
        else:
            trainer = TabularForensicTrainer(model, cfg, extra_metadata=extra_meta)
            train_summary = trainer.fit(X_tr, y_tr, X_va_es, y_va_es)

        # 7. Canonical validation prediction table — single score source (P1)
        evaluator = ModelEvaluator(experiment_dir=exp_dir, device="cpu")
        evaluator.config.feature_representation = {"feature_names": selected_names}
        if cfg.model_architecture == "tiny_mlp":
            model_eval = evaluator.model
            model_eval.eval()
            scores_list: List[np.ndarray] = []
            bs = max(64, cfg.batch_size)
            with torch.no_grad():
                for start in range(0, len(X_va), bs):
                    xb = torch.from_numpy(X_va[start : start + bs])
                    probs = torch.sigmoid(model_eval(xb)).squeeze(-1).cpu().numpy()
                    scores_list.append(np.atleast_1d(probs))
            val_scores = np.concatenate(scores_list, axis=0) if scores_list else np.array([], dtype=np.float64)
        else:
            val_scores = evaluator.model.predict_proba(X_va)

        pred_df = pd.DataFrame(
            {
                "sample_idx": meta_va["sample_idx"].to_numpy(dtype=np.int64),
                "image_id": meta_va["image_id"].astype(str).to_numpy(),
                "split": np.full(len(y_va), "validation", dtype=object),
                "label_a": meta_va["label_a"].to_numpy(dtype=np.int64),
                "label_b": meta_va["label_b"].to_numpy(dtype=np.int64),
                "generator_name": meta_va["generator_name"].astype(str).to_numpy(),
                "raw_score": np.asarray(val_scores, dtype=np.float64),
            }
        )[list(PREDICTION_COLUMNS)]
        pred_df = validate_prediction_dataframe(pred_df, expected_split="validation", expected_count=len(y_va))
        val_pred_path = os.path.join(exp_dir, "validation_predictions.parquet")

        # 8. Consistent validation results built from the canonical table above.
        #    Frozen threshold is selected exclusively on threshold_sel sample IDs.
        val_results = evaluator.evaluate_validation(
            threshold_criterion="balanced_accuracy",
            max_samples=max_val_samples,
            num_workers=0,
            run_robustness=False,
            feature_cache_dir=cache_dir_resolved,
            pred_df=pred_df,
            threshold_sel_ids=thr_sel_ids,
        )
        _atomic_write_parquet(pred_df, val_pred_path)

        ram_end = _get_ram_mb()
        elapsed = round(time.perf_counter() - t0, 3)

        final_meta = {
            "experiment_id": cfg.experiment_id,
            "status": "completed",
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "duration_sec": elapsed,
            "environment": env_info,
            "ram_start_mb": ram_start,
            "ram_end_mb": ram_end,
            "train_samples": int(len(y_tr)),
            "train_real_count": train_real_count,
            "train_ai_count": train_ai_count,
            "train_identity_hash": train_id_hash,
            "val_samples": int(len(y_va)),
            "val_real_count": val_real_count,
            "val_ai_count": val_ai_count,
            "val_identity_hash": val_id_hash,
            "feature_count": len(selected_names),
            "representation": rep_label,
            "frozen_threshold": float(val_results["frozen_threshold"]),
            "val_roc_auc": float(val_results["metrics"]["roc_auc"]),
            "val_pr_auc": float(val_results["metrics"]["pr_auc"]),
            "val_f1_score": float(val_results["metrics"]["f1_score"]),
            "train_summary": train_summary,
            "validation_predictions_path": val_pred_path,
        }
        _atomic_write_json(final_meta, meta_path)

        logger.info(
            "Completed '%s' in %.2fs | val_roc_auc=%.4f | thr=%.4f | RAM=%.1f MB",
            cfg.experiment_id,
            elapsed,
            val_results["metrics"]["roc_auc"],
            val_results["frozen_threshold"],
            ram_end,
        )
        return final_meta

    except Exception as exc:
        logger.exception("Experiment '%s' failed: %s", cfg.experiment_id, exc)
        _atomic_write_json(
            {
                "experiment_id": cfg.experiment_id,
                "status": "failed",
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "ram_mb": _get_ram_mb(),
            },
            meta_path,
        )
        raise

    finally:
        del model, trainer, evaluator, X_tr, y_tr, meta_tr, X_va, y_va, meta_va
        MemoryGuard.release()
        _close_logger(logger)


def dry_run_forensic_experiments(
    configs: Sequence[ExperimentConfig],
    device: str = "cpu",
    threads: int = DEFAULT_THREADS,
    dataset_dir: str = ForensicDataset.DEFAULT_DATASET_DIR,
) -> List[Dict[str, Any]]:
    """Validate configs, feature budgets, and expected stratified sample counts without training."""
    ds = ForensicDataset(dataset_dir=dataset_dir, split="train")
    y_full = ds.get_labels()
    n_total = len(y_full)
    n_real_full = int(np.sum(y_full == 0))
    n_ai_full = int(np.sum(y_full == 1))

    report: List[Dict[str, Any]] = []
    for cfg in configs:
        info = validate_forensic_experiment_config(cfg, device=device, dataset_dir=dataset_dir)
        chosen = build_stratified_subset_indices(
            labels=y_full.tolist(),
            fraction=cfg.train_fraction,
            seed=cfg.seed,
            split="train",
        )
        y_sub = y_full[chosen]
        report.append(
            {
                "experiment_id": cfg.experiment_id,
                "group": cfg.group,
                "model_architecture": cfg.model_architecture,
                "representation": info["representation_label"],
                "candidate_features": info["candidate_count"],
                "requested_budget": info["requested_budget"],
                "effective_features": info["effective_feature_count"],
                "train_fraction": cfg.train_fraction,
                "expected_train_total": int(len(y_sub)),
                "expected_train_real": int(np.sum(y_sub == 0)),
                "expected_train_ai": int(np.sum(y_sub == 1)),
                "full_train_total": n_total,
                "full_train_real": n_real_full,
                "full_train_ai": n_ai_full,
                "device": device,
                "threads": threads,
                "output_dir": cfg.output_dir,
            }
        )
    return report


def _select_forensic_configs(
    reg: ExperimentRegistry,
    experiment_id: Optional[str] = None,
    group: Optional[str] = None,
    run_all: bool = False,
    config_path: Optional[str] = None,
) -> List[ExperimentConfig]:
    if config_path is not None:
        return [ExperimentConfig.load(config_path)]
    if experiment_id is not None:
        cfg = reg.get(experiment_id)
        if cfg.pipeline != "forensic":
            raise ValueError(
                f"Experiment '{experiment_id}' belongs to pipeline '{cfg.pipeline}', not 'forensic'."
            )
        return [cfg]
    if group is not None:
        cfgs = [c for c in reg.filter(pipeline="forensic", group=group)]
        if not cfgs:
            raise ValueError(f"No forensic experiments found in group '{group}'.")
        return cfgs
    if run_all:
        return reg.filter(pipeline="forensic")
    raise ValueError("Provide --experiment-id, --group, --all, --config-path, or --list.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reliable CPU-first Forensics Multi-Experiment Training Runner."
    )
    parser.add_argument("--list", action="store_true", help="List all registered Forensics experiments and exit.")
    parser.add_argument("--experiment-id", type=str, default=None, help="Single registered Forensics experiment ID.")
    parser.add_argument("--group", type=str, default=None, help="Run all Forensics experiments in a registry group.")
    parser.add_argument("--all", action="store_true", help="Run all registered Forensics experiments sequentially.")
    parser.add_argument("--config-path", type=str, default=None, help="Path to a standalone config.json.")
    parser.add_argument("--resume", action="store_true", default=None, help="Skip completed experiments and resume incomplete ones.")
    parser.add_argument("--no-resume", action="store_true", help="Disable default resume behavior.")
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_COMPLETED, help="Overwrite already-completed experiments.")
    parser.add_argument("--dry-run", action="store_true", help="Validate configurations and report matrix without training.")
    parser.add_argument("--device", type=str, default=DEVICE, help="Compute device (default: cpu).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_ROOT, help="Base output directory.")
    parser.add_argument("--threads", type=int, default=MAX_CPU_THREADS, help="Max CPU threads (default: 4).")
    parser.add_argument("--dataset-dir", type=str, default=DATASET_DIR)
    parser.add_argument("--feature-cache-dir", type=str, default=FEATURE_CACHE_DIR)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap for smoke testing.")
    args = parser.parse_args()

    _configure_threads(args.threads)
    reg = build_default_registry()

    if args.list:
        forensic_cfgs = reg.filter(pipeline="forensic")
        for cfg in forensic_cfgs:
            print(
                f"{cfg.experiment_id}  [group={cfg.group} | arch={cfg.model_architecture} | "
                f"rep={cfg.feature_representation} | r={cfg.resolution} | frac={cfg.train_fraction}]"
            )
        print(f"Total registered forensic experiments: {len(forensic_cfgs)}")
        return

    # One-click default when invoked without selection flags (e.g. VS Code Run button)
    resume = RESUME_BY_DEFAULT if (args.resume is None and not args.no_resume) else bool(args.resume)
    if not any([args.experiment_id, args.group, args.all, args.config_path]):
        if RUN_MODE == "selected" and SELECTED_EXPERIMENT_IDS:
            configs = [reg.get(eid) for eid in SELECTED_EXPERIMENT_IDS]
        elif RUN_MODE == "group" and SELECTED_GROUP:
            configs = _select_forensic_configs(reg, group=SELECTED_GROUP)
        else:
            configs = _select_forensic_configs(reg, run_all=True)
    else:
        configs = _select_forensic_configs(
            reg,
            experiment_id=args.experiment_id,
            group=args.group,
            run_all=args.all,
            config_path=args.config_path,
        )

    out_root = resolve_repo_path(args.output_dir)
    ds_dir = resolve_repo_path(args.dataset_dir)
    cache_dir = resolve_repo_path(args.feature_cache_dir)

    adjusted_configs: List[ExperimentConfig] = []
    for cfg in configs:
        c = ExperimentConfig.from_dict(cfg.to_dict())
        if args.seed is not None:
            c.seed = int(args.seed)
        c.output_dir = os.path.join(out_root, c.experiment_id)
        c.checkpoint_dir = os.path.join(c.output_dir, "checkpoints")
        adjusted_configs.append(c)

    if args.dry_run:
        summary = dry_run_forensic_experiments(
            adjusted_configs,
            device=args.device,
            threads=args.threads,
            dataset_dir=ds_dir,
        )
        print(json.dumps({"total_experiments": len(summary), "experiments": summary}, indent=2))
        return

    policy = ResourceSafetyPolicy(
        min_available_ram_gb=MIN_AVAILABLE_RAM_GB,
        max_process_ram_gb=MAX_PROCESS_RAM_GB,
        min_free_disk_gb=MIN_FREE_DISK_GB,
        max_cpu_threads=args.threads,
    )
    preflight = preflight_forensics(
        dataset_dir=ds_dir,
        output_root=out_root,
        cache_dir=cache_dir,
        policy=policy,
    )
    print(f"[FORENSICS] Preflight OK: device={preflight['device']} | threads={preflight['cpu_threads']} | "
          f"avail_ram={preflight['ram']['sys_available_ram_mb']:.0f}MB | free_disk={preflight['free_disk_gb']}GB | "
          f"experiments={len(adjusted_configs)}")

    guard = MemoryGuard(policy)
    results: List[Dict[str, Any]] = []
    counts = {"completed": 0, "skipped": 0, "failed": 0, "interrupted": 0}
    try:
        for idx, cfg in enumerate(adjusted_configs, start=1):
            print(f"[{idx}/{len(adjusted_configs)}] Forensics: {cfg.experiment_id}")
            try:
                res = run_forensic_experiment(
                    cfg,
                    resume=resume,
                    overwrite=args.overwrite,
                    device=args.device,
                    threads=args.threads,
                    dataset_dir=ds_dir,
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
        summary_report = {
            "pipeline": "forensic",
            "counts": counts,
            "total_requested": len(adjusted_configs),
            "results": results,
        }
        atomic_write_json(summary_report, os.path.join(out_root, "forensics_run_summary.json"))
        print(f"[FORENSICS SUMMARY] {counts}")


if __name__ == "__main__":
    main()
