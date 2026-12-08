# Phase 8 - Training-Set Performance Audit

**Status:** COMPLETE  
**Audit verdict:** PASS - the exact training population was reconstructed and verified.  
**Scope:** three Phase 7 models, evaluated in-sample on the 42,000 samples used to fit each checkpoint.  
**Training performed:** none. No checkpoint, config, feature cache, threshold, or existing output was modified.

## 1. Executive summary

All three models used the **full Phase 6 training population**: 42,000 samples (7,000 real / 35,000 AI), with no subsampling and no excluded training rows. Their canonical training identity is 1c88eebe884096e2, and every checkpoint embeds that same identity and a 42,000-sample count.

In-sample performance is higher than out-of-sample performance for every metric and model, as expected for a training-set audit. The degradation is small from training to validation and larger from validation to test. The results are therefore consistent with ordinary in-sample optimism and with the already-observed validation-to-test generalization gap; they are not evidence that any model was trained on validation or test data.

The ranking by training ROC-AUC is **MLP-large > XGB-PCA83 > MLP-small**. This is not a model-selection result: all three checkpoints were fixed before this audit, and no test-based selection was performed. The highest test ROC-AUC remains MLP-small (0.9616), while MLP-large remains the strongest validation model (0.9940) and has the highest training ROC-AUC (0.9990).

## 2. Exact training population

The training population was reconstructed from data/forensic_dataset/dataset_manifest.csv and the canonical data/forensic_dataset/features.parquet, which is the Phase 6 fast path for train at 256x256. The manifest and the ForensicDataset loader agree row-for-row on sample order, sample IDs, and labels.

| Property | Value |
|---|---:|
| Training samples used per model | 42,000 |
| Real samples | 7,000 |
| AI samples | 35,000 |
| Unique image IDs | 42,000 |
| Unique sample_idx values | 42,000 |
| Identity hash | 1c88eebe884096e2 |
| Train fraction (all three) | 1.00 |
| Excluded training rows | 0 |

The identity hash is SHA-256 over the ordered lines sample_idx:image_id followed by a newline, truncated to 16 hexadecimal characters. It matches the Phase 6 experiment metadata and the checkpoint metadata for all three models.

Generator composition of the training population is exactly balanced across the six classes:

| Generator | Training rows |
|---|---:|
| Real | 7,000 |
| SD2.1 | 7,000 |
| SDXL | 7,000 |
| SD3 | 7,000 |
| DALL-E3 | 7,000 |
| Midjourney | 7,000 |

Because train_fraction = 1.0 for each experiment, there is no fractional-fit subset to isolate. The evaluated population is exactly the population used for fitting: **all 42,000 rows**, not a superset and not a filtered subset.

## 3. Checkpoints and preprocessing

| Experiment | Best checkpoint SHA-256 (prefix) | Compatibility key | Frozen threshold | Feature input |
|---|---|---|---:|---|
| forensic_mlp_small_b111_r256_f100 | 004816cc1ea64e3f... | 6cff9a70d5f8c5dc | 0.794497 | 111 forensic features |
| forensic_mlp_large_b111_r256_f100 | d86519e50f9cc467... | 5b98c812054acbcf | 0.915650 | 111 forensic features |
| forensic_xgb_default_b111_pca83_r256_f100 | cbde684ca2d5e5ca... | 68c2186c5baf5e07 | 0.884513 | 111 features to train-fitted PCA(83) |

Full SHA-256 values are recorded in evaluation_summary.json and verification.json. Each checkpoint compatibility key matches its config.json. The checkpoint extra_metadata.feature_names list matches selected_features.json exactly, including order.

The two MLPs consume the 111 selected features directly. XGBoost consumes the **83-component train-fitted StandardScaler + PCA** representation. The existing transformed training cache was used without refitting:

- PCA fit split: train
- PCA fit samples: 42,000
- PCA components: 83
- Scaler: standard
- Cache key: e00ca9d8f13c70b0
- Verification: cached transformed matrix equals the loaded train-fitted scaler/PCA transform exactly; labels and sample_idx order also match.

No validation or test data was used to fit the scaler, PCA, feature selection, or model.

## 4. Inference protocol

Each checkpoint was loaded in evaluation mode from checkpoints/best_checkpoint.pt. Training features were loaded in the canonical order and scored with the same model path used in Phase 6/7. Labels were attached only after scores were produced.

Threshold-dependent metrics use the **frozen Phase 6 thresholds** above. All thresholds originate from threshold_sel_2700; none was re-fit, shifted, or selected using training, validation, or test labels during this audit. The binary rule is raw_score >= threshold.

No model was trained, fine-tuned, calibrated, or retrained. No feature was added or transformed beyond the existing model-specific preprocessing.

## 5. Training vs validation vs test

Validation is the full 9,000-row Phase 6 validation split; test is the full 45,000-row Phase 7 test split. Both are out-of-sample.

| Model | Train ROC-AUC | Val ROC-AUC | Test ROC-AUC | Train BA | Val BA | Test BA | Abs. diff AUC train-test |
|---|---:|---:|---:|---:|---:|---:|---:|
| forensic_mlp_small_b111_r256_f100 | 0.9961 | 0.9909 | 0.9616 | 0.9709 | 0.9543 | 0.8977 | 0.0345 |
| forensic_mlp_large_b111_r256_f100 | 0.9990 | 0.9940 | 0.9609 | 0.9832 | 0.9633 | 0.8902 | 0.0381 |
| forensic_xgb_default_b111_pca83_r256_f100 | 0.9974 | 0.9683 | 0.9496 | 0.9536 | 0.9088 | 0.8737 | 0.0478 |

### forensic_mlp_small_b111_r256_f100

Frozen threshold: **0.794497**; training rows: **42,000**.

| Metric | Training | Validation | Test | Abs. diff train-val | Abs. diff train-test | Abs. diff val-test |
|---|---:|---:|---:|---:|---:|---:|
| ROC-AUC | 0.9961 | 0.9909 | 0.9616 | 0.0052 | 0.0345 | 0.0293 |
| PR-AUC | 0.9992 | 0.9979 | 0.9917 | 0.0013 | 0.0075 | 0.0062 |
| Accuracy | 0.9712 | 0.9630 | 0.8731 | 0.0082 | 0.0981 | 0.0899 |
| Balanced accuracy | 0.9709 | 0.9543 | 0.8977 | 0.0166 | 0.0732 | 0.0566 |
| Precision | 0.9939 | 0.9880 | 0.9850 | 0.0059 | 0.0089 | 0.0030 |
| Recall | 0.9713 | 0.9673 | 0.8608 | 0.0040 | 0.1105 | 0.1065 |
| F1-score | 0.9825 | 0.9776 | 0.9187 | 0.0050 | 0.0638 | 0.0588 |
| Specificity | 0.9704 | 0.9413 | 0.9347 | 0.0291 | 0.0358 | 0.0067 |

Training, validation, and test confusion matrices at the frozen threshold:

| Split | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Training | 6793 | 207 | 1003 | 33997 |
| Validation | 1412 | 88 | 245 | 7255 |
| Test | 7010 | 490 | 5220 | 32280 |

### forensic_mlp_large_b111_r256_f100

Frozen threshold: **0.915650**; training rows: **42,000**.

| Metric | Training | Validation | Test | Abs. diff train-val | Abs. diff train-test | Abs. diff val-test |
|---|---:|---:|---:|---:|---:|---:|
| ROC-AUC | 0.9990 | 0.9940 | 0.9609 | 0.0050 | 0.0381 | 0.0331 |
| PR-AUC | 0.9998 | 0.9987 | 0.9919 | 0.0011 | 0.0079 | 0.0068 |
| Accuracy | 0.9757 | 0.9616 | 0.8488 | 0.0141 | 0.1269 | 0.1128 |
| Balanced accuracy | 0.9832 | 0.9633 | 0.8902 | 0.0199 | 0.0930 | 0.0731 |
| Precision | 0.9989 | 0.9930 | 0.9886 | 0.0059 | 0.0102 | 0.0043 |
| Recall | 0.9719 | 0.9607 | 0.8281 | 0.0113 | 0.1439 | 0.1326 |
| F1-score | 0.9852 | 0.9766 | 0.9012 | 0.0087 | 0.0840 | 0.0753 |
| Specificity | 0.9944 | 0.9660 | 0.9524 | 0.0284 | 0.0420 | 0.0136 |

Training, validation, and test confusion matrices at the frozen threshold:

| Split | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Training | 6961 | 39 | 982 | 34018 |
| Validation | 1449 | 51 | 295 | 7205 |
| Test | 7143 | 357 | 6448 | 31052 |

### forensic_xgb_default_b111_pca83_r256_f100

Frozen threshold: **0.884513**; training rows: **42,000**.

| Metric | Training | Validation | Test | Abs. diff train-val | Abs. diff train-test | Abs. diff val-test |
|---|---:|---:|---:|---:|---:|---:|
| ROC-AUC | 0.9974 | 0.9683 | 0.9496 | 0.0291 | 0.0478 | 0.0187 |
| PR-AUC | 0.9995 | 0.9925 | 0.9886 | 0.0070 | 0.0109 | 0.0039 |
| Accuracy | 0.9260 | 0.8929 | 0.8481 | 0.0331 | 0.0778 | 0.0448 |
| Balanced accuracy | 0.9536 | 0.9088 | 0.8737 | 0.0448 | 0.0799 | 0.0351 |
| Precision | 0.9989 | 0.9850 | 0.9794 | 0.0139 | 0.0195 | 0.0056 |
| Recall | 0.9121 | 0.8849 | 0.8353 | 0.0272 | 0.0768 | 0.0496 |
| F1-score | 0.9536 | 0.9323 | 0.9016 | 0.0213 | 0.0519 | 0.0306 |
| Specificity | 0.9951 | 0.9327 | 0.9121 | 0.0625 | 0.0830 | 0.0205 |

Training, validation, and test confusion matrices at the frozen threshold:

| Split | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Training | 6966 | 34 | 3075 | 31925 |
| Validation | 1399 | 101 | 863 | 6637 |
| Test | 6841 | 659 | 6175 | 31325 |

## 6. Findings

1. **In-sample optimism is present but modest at the score level.** Training ROC-AUC exceeds validation ROC-AUC by 0.0050-0.0291. MLP-large has the smallest train-to-validation AUC gap (0.0050); XGB-PCA83 has the largest (0.0291).
2. **Validation-to-test degradation is larger than training-to-validation degradation for both MLPs.** MLP-small loses 0.0293 test AUC relative to validation and MLP-large loses 0.0331; XGB-PCA83 loses 0.0187. The test split is therefore harder than validation for the two strongest validation models, rather than the training fit being the only source of the gap.
3. **Operating-point behavior differs materially by model.** At the frozen threshold, MLP-large has the best training balanced accuracy (0.9832), while XGB-PCA83 has the lowest training balanced accuracy (0.9536) because its frozen threshold yields substantially more false negatives (3,075) than the MLPs despite near-perfect precision.
4. **Specificity is high in-sample but does not remain equally high out-of-sample.** MLP-large training specificity is 0.9944 versus 0.9524 on test; XGB-PCA83 is 0.9951 versus 0.9121. This is consistent with the fixed threshold being applied to a harder test population, not with threshold tuning.
5. **The training ranking is not a selection rule.** MLP-large is first in-sample and on validation but second on test. MLP-small is third in-sample and on validation but first on test. No model was selected or promoted on the basis of these training metrics.

The gap pattern does not indicate leakage: training metrics were calculated only on the 42,000 fitting rows, using labels that were already part of fitting. Validation and test metrics were read from the existing Phase 6/7 outputs and independently recomputed.

## 7. Verification

| Check | Result |
|---|---|
| Exact training population reconstructed | PASS - 42,000 rows, manifest and feature table agree |
| Training identity hash | PASS - 1c88eebe884096e2 for all three |
| Training label counts | PASS - 7,000 real / 35,000 AI |
| Unique training sample IDs and image IDs | PASS - 42,000 / 42,000 |
| Checkpoint identity | PASS - best checkpoints loaded; SHA-256 recorded |
| Checkpoint compatibility keys | PASS - match configs |
| Feature ordering | PASS - checkpoint order equals selected-feature order |
| XGBoost PCA provenance | PASS - train-fitted scaler/PCA; no refit |
| Prediction count | PASS - 42,000 per model |
| Prediction schema and split | PASS - exact seven columns; split=train |
| Finite scores | PASS - no NaN/Inf |
| Frozen-threshold provenance | PASS - all from threshold_sel_2700 |
| Metric recomputation | PASS - zero discrepancy from saved predictions |
| Validation/test metric reuse | PASS - matches Phase 7 table within 1e-9 |

## 8. Artifacts

- train_results.csv - one row per model with training metrics and confusion counts
- train_predictions/ - 42,000-row training predictions per model
- train_vs_validation_vs_test.csv - wide comparison with all absolute split differences
- evaluation_summary.json - metrics, comparisons, provenance, and resource record
- audit_report.md - this report
- verification.json - machine-readable verification record

## 9. Resource use and limitations

Runtime was 1.81 s with four CPU threads. Peak process RSS was 1.46 GB; available RAM at completion was 8.57 GB; free disk was 24.04 GB. All runs were sequential.

These are deliberately **in-sample** metrics and are not estimates of generalization. They should not be compared to test metrics as if all three splits were exchangeable: the training rows participated in fitting, while validation and test rows did not. The audit establishes the magnitude and direction of in-sample optimism for the fixed checkpoints; it does not establish a new model ranking.
