# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `192` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `51613247fa6b9a1a…`, compatibility key `bc20c571559cc625`)
- **Frozen threshold:** `0.979818` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9988 | 0.9922 | 0.0066 |
| average_precision | 0.9997 | 0.9982 | 0.0015 |
| pr_auc_trapezoidal | 0.9997 | 0.9982 | 0.0015 |
| accuracy | 0.9767 | 0.9497 | 0.0270 |
| balanced_accuracy | 0.9819 | 0.9555 | 0.0265 |
| precision | 0.9979 | 0.9925 | 0.0054 |
| recall | 0.9741 | 0.9468 | 0.0273 |
| specificity | 0.9897 | 0.9641 | 0.0256 |
| f1_score | 0.9859 | 0.9691 | 0.0168 |
| tpr_at_1pct_fpr | 0.9734 | 0.8651 | 0.1083 |
| tpr_at_5pct_fpr | 0.9962 | 0.9637 | 0.0325 |
| tpr_at_10pct_fpr | 0.9991 | 0.9858 | 0.0133 |
| fpr_real | 0.0103 | 0.0359 | 0.0256 |
| fnr_ai | 0.0259 | 0.0532 | 0.0273 |
| brier_score | 0.0093 | 0.0254 | 0.0161 |
| ece_10bin | 0.0068 | 0.0217 | 0.0149 |

### Train confusion matrix

- TN=6928 FP=72 FN=905 TP=34064

### Test confusion matrix

- TN=7231 FP=269 FN=1995 TP=35493

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9265 | 0.9265 | 0.9237 | 0.9842 | 0.9809 |
| SDXL | 15000 | 0.9671 | 0.9671 | 0.9672 | 0.9958 | 0.9955 |
| SD3 | 15000 | 0.9602 | 0.9602 | 0.9600 | 0.9935 | 0.9932 |
| DALL-E3 | 15000 | 0.9605 | 0.9605 | 0.9603 | 0.9933 | 0.9929 |
| Midjourney | 14988 | 0.9630 | 0.9630 | 0.9630 | 0.9942 | 0.9936 |
| Real | 7500 | 0.9641 | — | — | — | — |
| AI (all) | 37488 | 0.9468 | — | — | — | — |

## Efficiency

- Parameters: 1,519,313
- MACs: 45,026,048
- Latency (GPU batch): 0.230 ms/img
- End-to-end throughput: train 494 img/s, test 205 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100/plots/`, confusion matrices in `confusion_matrices/`
