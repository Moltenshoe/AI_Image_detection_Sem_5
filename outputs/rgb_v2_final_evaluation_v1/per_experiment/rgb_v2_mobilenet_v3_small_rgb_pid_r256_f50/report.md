# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `256` | **train_fraction (training):** `0.5`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `50738d65420ee292…`, compatibility key `deefe032e9eab01c`)
- **Frozen threshold:** `0.900643` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9980 | 0.9939 | 0.0042 |
| average_precision | 0.9995 | 0.9986 | 0.0009 |
| pr_auc_trapezoidal | 0.9995 | 0.9986 | 0.0009 |
| accuracy | 0.9867 | 0.9720 | 0.0148 |
| balanced_accuracy | 0.9808 | 0.9585 | 0.0223 |
| precision | 0.9944 | 0.9876 | 0.0068 |
| recall | 0.9897 | 0.9787 | 0.0110 |
| specificity | 0.9720 | 0.9384 | 0.0336 |
| f1_score | 0.9920 | 0.9831 | 0.0089 |
| tpr_at_1pct_fpr | 0.9548 | 0.8733 | 0.0814 |
| tpr_at_5pct_fpr | 0.9972 | 0.9686 | 0.0286 |
| tpr_at_10pct_fpr | 0.9993 | 0.9934 | 0.0059 |
| fpr_real | 0.0280 | 0.0616 | 0.0336 |
| fnr_ai | 0.0103 | 0.0213 | 0.0110 |
| brier_score | 0.0088 | 0.0196 | 0.0108 |
| ece_10bin | 0.0065 | 0.0166 | 0.0101 |

### Train confusion matrix

- TN=6804 FP=196 FN=361 TP=34608

### Test confusion matrix

- TN=7038 FP=462 FN=799 TP=36689

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9543 | 0.9543 | 0.9550 | 0.9934 | 0.9928 |
| SDXL | 15000 | 0.9583 | 0.9583 | 0.9591 | 0.9947 | 0.9941 |
| SD3 | 15000 | 0.9585 | 0.9585 | 0.9593 | 0.9923 | 0.9913 |
| DALL-E3 | 15000 | 0.9610 | 0.9610 | 0.9619 | 0.9939 | 0.9934 |
| Midjourney | 14988 | 0.9607 | 0.9607 | 0.9615 | 0.9952 | 0.9944 |
| Real | 7500 | 0.9384 | — | — | — | — |
| AI (all) | 37488 | 0.9787 | — | — | — | — |

## Efficiency

- Parameters: 1,519,313
- MACs: 79,229,952
- Latency (GPU batch): 0.315 ms/img
- End-to-end throughput: train 350 img/s, test 176 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50/plots/`, confusion matrices in `confusion_matrices/`
