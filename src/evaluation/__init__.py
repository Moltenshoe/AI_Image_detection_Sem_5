"""Block 4 — Evaluation, Comparison, Robustness & Reporting Package."""

from .analysis import (
    analyze_by_generator,
    analyze_errors,
    analyze_real_vs_ai,
    measure_model_efficiency,
)
from .comparison import compare_experiments
from .evaluator import ModelEvaluator
from .metrics import compute_binary_metrics, compute_tpr_at_fpr, select_threshold_on_validation
from .report import generate_markdown_report
from .robustness import COMPRESSION_GRID, evaluate_compression_robustness

__all__ = [
    "COMPRESSION_GRID",
    "ModelEvaluator",
    "analyze_by_generator",
    "analyze_errors",
    "analyze_real_vs_ai",
    "compare_experiments",
    "compute_binary_metrics",
    "compute_tpr_at_fpr",
    "evaluate_compression_robustness",
    "generate_markdown_report",
    "measure_model_efficiency",
    "select_threshold_on_validation",
]
