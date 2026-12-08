# Phase 10 — Missing-Data and Coverage Report

## Evidence boundary

This report distinguishes absent records from records that exist but are unreliable or only partial. It does not synthesize training metrics from predictions, run inference, or fill missing values. Saved predictions are linked by path; they are not duplicated in the Phase 10 folder. Empty CSV cells indicate unavailable/not applicable; literal `NaN` in a raw history record is a saved NaN, not an imputed value.

## Run and artifact coverage

| Evidence item | Coverage | Notes |
|---|---:|---|
| Root-qualified trained runs | 123 | 75 Phase 6 + 44 historical-unreliable + 3 benchmark + 1 interrupted RGB; repeated experiment IDs remain separate. |
| Best checkpoints found | 123 | Checkpoint contents were read only to extract persisted estimator metadata/history. |
| Training-history JSON files | 123 | All inventoried runs have a JSON history file; raw rows retained. |
| Recovered GBDT round histories | 75 | Per-round `evals_result_` present in the checkpoint for the identified XGB/CatBoost/LightGBM runs. |
| Saved validation metric rows | 200 | Includes partition-specific rows where the source schema exposes them. |
| Saved Phase 7 test metric rows | 75 | Full 45,000-image test evaluation for Phase 6 runs only. |
| Saved Phase 8 train metric rows | 3 | Three exact checkpoint-hash matches; 42,000 training rows each. |
| Runs without saved train split metrics | 120/123 | Training-loss history is not equivalent to final train-set classification metrics. |
| Runs without saved test split metrics | 48/123 | No test results are inferred for historical, benchmark, or RGB runs. |
| Runs without saved per-generator train metrics | 123/123 | Phase 8 does not persist per-generator train metric tables. |
| GBDT runs lacking checkpoint round curves | 0 | Check `epoch_history.csv`; if >0, only the one-row wrapper history is available. |

## Specific missing or limited records

### Training dynamics

- **XGBoost / LightGBM:** estimator validation log-loss by boosting round exists in serialized checkpoints. Per-round train loss is not saved; per-round accuracy, ROC-AUC, PR-AUC, balanced accuracy, precision/recall, specificity, confusion counts, gradient/hessian statistics, and validation predictions are not present in the training history. Best iteration/round count are recorded where exposed by the estimator. A full train–validation loss gap cannot be calculated from these curves.
- **CatBoost:** train and validation Logloss curves are preserved by the checkpoint. Other per-round classification metrics and per-round timings are absent except for the one Phase 6 run whose root CatBoost timing log matched all 500 checkpoint rounds exactly; elapsed times for other runs are not fabricated.
- **Logistic regression:** the source history is a four-candidate C grid with validation log-loss and a selected flag, not an epoch history. The train-loss field is stored as NaN. No per-iteration objective trajectory, learning-rate history, or per-C classification metrics were saved. Solver `n_iter_` for the selected checkpoint is reported when present, but it does not reconstruct all candidate iteration histories.
- **TinyMLP / RGB CNN:** per-epoch train/validation BCE and LR are present, but per-epoch threshold-free AUC/PR-AUC and thresholded classification metrics are not. The RGB run contains 9/20 epochs, status `running`, and no final validation metrics/predictions; its best/last checkpoints do not establish a completed run.
- **Early-stopping state:** neural epoch histories and checkpoint metadata allow the recorded best epoch/available run length to be compared with configured max epochs. For GBDTs, best iteration and number of rounds are used only to report stop-versus-budget observations; the exact patience counter at each round was not persisted. Logistic regression uses C-grid selection, not the generic config early-stopping fields.

### Split-level metrics and predictions

- **Phase 6 validation:** full-validation and threshold-selection metrics are present in schema-v2 `validation_results.json` for all 75 runs. Both partitions are preserved separately. **Historical 44 runs:** their top-level saved validation metrics cover 2,700 samples; their per-generator records appear to cover the full validation population based on the group counts, but are unreliable because of the documented feature-order mismatch. **Benchmark Phase 3:** schema-v2 validation records exist for its three separate runs.
- **Phase 7 test:** existing test `metrics.json`, per-generator records, and prediction parquet files cover all 75 Phase 6 runs. These are included as already-saved results only; no test-driven model selection or ranking is performed.
- **Phase 8 train:** saved metrics and prediction tables cover only three checkpoints (MLP-small, MLP-large, XGB-PCA83), matched by SHA-256. There are no saved train-set metric summaries or train per-generator metrics for the other runs. The 3 training prediction tables are referenced, not copied.
- **Historical / benchmark / RGB test:** no matching saved Phase 7 full-test evaluation is attached to the historical 44, benchmark 3, or RGB partial run. No test metrics are derived.
- **Prediction provenance:** Phase 6 and benchmark validation predictions, historical validation predictions, Phase 7 test predictions, and Phase 8 train predictions are linked from `run_inventory.csv` where present. Their contents were not rescored for this audit.

### Reliability, completeness, and scope

- All 44 forensic run IDs listed in `outputs/experiments/HISTORICAL_UNRELIABLE.json` are retained but tagged `unreliable_for_performance_comparison_feature_order_mismatch`. Do not use their validation values, early-stopping choices, or checkpoint comparisons as valid performance evidence.
- The RGB experiment metadata remains `running` although no matching active process was found during the audit. The stored 9/20 epoch history is reported as partial; the cause of termination is not inferred from the metadata.
- The saved `config.json` has generic optimizer/scheduler/batch-size/epoch settings even for estimators that do not use them. `run_configurations.csv` retains the raw config and separately flags fields that are not applied by the estimator path; do not interpret generic AdamW `lr=0.001` as XGBoost learning rate. XGBoost uses the saved `model_params.learning_rate` (typically 0.05).
- A checkpoint loss curve does not supply final train-set classification metrics. No derived train metrics or predictions have been created.
- All recorded seeds are retained per run. The audit does not infer run-to-run variance, unseen-generator generalization, duplicate-cluster uncertainty, or causal effects from the single recorded seed and shared split.
- No trained AE, hybrid AE, or late-fusion run/checkpoint was found among the inventoried training-run roots. Those pipelines remain planned/implemented but not executed at full scale per the current project status.

## Audit interpretation

“Missing” means not present in the saved source artifacts checked for these runs; it does not mean the value could not be regenerated by training/inference. Regeneration is intentionally outside this audit. For future runs, persist per-round/epoch histories and split-level predictions/metrics at training time, along with explicit optimizer/estimator settings and status, rather than relying on a one-row wrapper summary or mutable root-level logs.
