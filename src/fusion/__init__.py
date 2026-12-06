"""Unified Three-Pipeline Late-Fusion Package (Forensics + RGB + AE)."""

from .evaluation import (
    FUSION_METHODS,
    compute_complementarity_analysis,
    run_late_fusion_from_aligned_dfs,
)
from .late_fusion import (
    EqualWeightFusion,
    LearnedWeightedFusion,
    LogisticStackingFusion,
    ScoreCalibrator,
    UnifiedLateFusionEnsemble,
    get_fusion_validation_partitions,
)
from .predictors import (
    align_pipeline_predictions,
    predict_ae_bundle,
    predict_forensic_or_rgb,
    standardize_ae_scores_dataframe,
)

__all__ = [
    "EqualWeightFusion",
    "FUSION_METHODS",
    "LearnedWeightedFusion",
    "LogisticStackingFusion",
    "ScoreCalibrator",
    "UnifiedLateFusionEnsemble",
    "align_pipeline_predictions",
    "compute_complementarity_analysis",
    "get_fusion_validation_partitions",
    "predict_ae_bundle",
    "predict_forensic_or_rgb",
    "run_late_fusion_from_aligned_dfs",
    "standardize_ae_scores_dataframe",
]
