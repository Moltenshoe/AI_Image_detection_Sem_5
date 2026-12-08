# Block 4 — Evaluation and Experiments

## Status

**Evaluation framework implemented (`src/evaluation/`, `src/fusion/`, `src/ae/evaluation.py`, and standalone `test_run.py` runners) and verified by unit/integration tests (`tests/test_block4_verification.py`, `tests/test_late_fusion_and_alignment.py`, `tests/test_test_runners.py`).**

**Full-scale test execution status:**
- **Forensics validation:** 75/75 registered experiments completed (`validation_results.json`, `validation_predictions.parquet`).
- **Forensic test evaluation:** **75/75 experiments evaluated on the complete 45,000-image test split** with frozen `threshold_sel_2700` thresholds (`outputs/phase7_test_evaluation_v1/`). No test labels, generator labels or metadata entered inference.
- **RGB, AE and fusion test evaluations (`src/rgb/test_run.py`, `src/ae/test_run.py`, `src/fusion/test_run.py`):** **Not yet completed at full scale.** Validation metrics must not be presented as final test results for those pipelines.
- **Phase 8/9/10 audits:** Phase 8 reproduced the leading checkpoints on all 42,000 training rows with zero metric discrepancies. Phase 9 completed the training-dynamics, score-shift, threshold-portability and error-complementarity audit ([`PHASE9_REPORT.md`](../outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md)). Phase 10 provides a read-only inventory of saved histories, configurations, split/per-generator metrics, and prediction references across 123 root-qualified run directories ([analysis](../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md); [coverage gaps](../outputs/phase10_training_history_audit_v1/missing_data_report.md)). Mean test ROC-AUC over all 75 forensic experiments is 0.8488 (median 0.8824); the best audited candidate is MLP-small at 0.9616 ROC-AUC and 0.8977 balanced accuracy. These are comparative results on a now-opened test split, not an unbiased winner claim.

---

## 1. Core Classification Metrics (`src/evaluation/metrics.py`)

`compute_binary_metrics` computes:
- `roc_auc`, `pr_auc`
- `accuracy`, `balanced_accuracy`
- `precision`, `recall`, `f1_score`
- `tpr_at_1pct_fpr`, `tpr_at_5pct_fpr` (`compute_tpr_at_fpr`)
- `fpr_real`, `fnr_ai`
- `confusion_matrix` (`tn`, `fp`, `fn`, `tp`)

Threshold selection (`select_threshold_on_validation`) is strictly restricted to `split == "validation"` (raises `ValueError` if called on `test`) and supports `balanced_accuracy` (default), `youden_j`, or `f1`.

---

## 2. Prediction Interface & Split Alignment

All pipelines emit standardized prediction tables matching `PREDICTION_COLUMNS` (`src/training/resource_safety.py`, `src/fusion/predictors.py`):
- `sample_idx` (int)
- `image_id` (str, e.g. `validation_000000`, `test_000000`)
- `split` (str: `validation` or `test`)
- `label_a` (int: `0 = real`, `1 = AI-generated`)
- `label_b` (int: `0 = Real, 1 = SD2.1, 2 = SDXL, 3 = SD3, 4 = DALL-E3, 5 = Midjourney`, or `-1` if unavailable)
- `generator_name` (str)
- `raw_score` (float64; higher score consistently indicates AI-generated, `label_a == 1`)

### 3-Way Disjoint Validation Partition (`get_fusion_validation_partitions`)
The 9,000-sample `validation` split is deterministically partitioned into three disjoint stratified sets:
1. `ae_val` (40% = 3,600 samples): AE early stopping & best checkpoint selection.
2. `fusion_cal` (30% = 2,700 samples): Hybrid AE fusion & Unified Late Fusion calibration/fitting.
3. `threshold_sel` (30% = 2,700 samples): Untouched validation partition for final threshold selection.

The 45,000-sample `test` split remains completely untouched until final evaluation with frozen checkpoints and frozen thresholds.

---

## 3. Evaluation Workflows Implemented

### A. Independent Model Evaluation (`src/*/test_run.py`, `src/evaluation/test_artifacts.py`)
- `src/forensics/test_run.py` -> `outputs/evaluation/forensic/<experiment_id>/`
- `src/rgb/test_run.py` -> `outputs/evaluation/rgb/<experiment_id>/`
- `src/ae/test_run.py` -> `outputs/evaluation/ae/<experiment_id>/`
- Standard artifacts (`save_standard_test_outputs`): `metrics.json`, `predictions.parquet`, `per_generator_metrics.csv`, `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `score_distribution.png`, `report.md`.

### B. Per-Generator Evaluation (`src/evaluation/analysis.py`)
- `analyze_by_generator` computes per-generator metrics across `Label_B` categories (`Real`, `SD2.1`, `SDXL`, `SD3`, `DALL-E3`, `Midjourney`).
- *Note:* Defactify `train`, `validation`, and `test` splits share the same 5 AI generator families (`1..5`); leave-one-generator-out rotation remains a protocol design for unseen-generator evaluation and has not yet been executed.

### C. Compression Robustness (`src/evaluation/robustness.py`, `src/ae/robustness.py`)
- `evaluate_compression_robustness` evaluates symmetric JPEG compression across `COMPRESSION_GRID = ("Clean", Q95, Q80, Q60, Q40, Q20)`.
- `src/ae/robustness.py` additionally implements evaluation-time resize, Gaussian blur, and Gaussian noise perturbations.
- Full-scale robustness sweeps have not yet been executed across trained models.

### D. Data-Budget, Feature-Budget & Model Comparisons (`src/evaluation/comparison.py`)
- Registered forensic experiments cover feature budgets `{111, 64, 32, 16, 8}`, branch ablations (`A, B, C_LBP, D_MFR, E, AB, ABE, ABCD`), training fractions `{10%, 25%, 50%, 75%, 100%}`, and 5 model architectures.
- Registered RGB experiments cover Modes `A–D`, resolutions `{128, 192, 224, 256}`, training fractions `{10%, 25%, 50%, 100%}`, and MobileNetV3-Small / ShuffleNetV2.

### E. Efficiency Measurements (`src/ae/benchmark.py`, `src/evaluation/evaluator.py`, `src/training/resource_safety.py`)
- Parameter counts, model file sizes, latency, RAM/RSS, and CUDA VRAM snapshots are instrumented in the training/evaluation runners and `src/ae/benchmark.py`.

### F. Late-Fusion Calibration & Testing (`src/fusion/`)
- Calibration (`src/fusion/cli.py` -> `outputs/fusion/`) fits `ScoreCalibrator` (`platt`/`minmax`/`none`) and fusion combiners (`equal_weight`, `learned_weighted`, `logistic_stacking`) strictly on `fusion_cal`, and freezes thresholds on `threshold_sel`.
- Test evaluation (`src/fusion/test_run.py` -> `outputs/evaluation/fusion/<run_name>/`) evaluates individual pipelines + all fusion variants on `test` and computes complementarity (`compute_complementarity_analysis`).
