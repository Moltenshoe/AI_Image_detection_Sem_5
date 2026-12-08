# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_r256_f100`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb` (3ch)
- **Resolution:** `256` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `fd17646203791b4e…`, compatibility key `3047c971f4d7de2f`)
- **Frozen threshold:** `0.932657` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9523 | 0.8416 | 0.1107 |
| average_precision | 0.9887 | 0.9645 | 0.0242 |
| pr_auc_trapezoidal | 0.9887 | 0.9645 | 0.0242 |
| accuracy | 0.8913 | 0.7143 | 0.1770 |
| balanced_accuracy | 0.8846 | 0.7781 | 0.1064 |
| precision | 0.9727 | 0.9643 | 0.0083 |
| recall | 0.8947 | 0.6824 | 0.2123 |
| specificity | 0.8744 | 0.8739 | 0.0006 |
| f1_score | 0.9321 | 0.7993 | 0.1328 |
| tpr_at_1pct_fpr | 0.4364 | 0.3201 | 0.1163 |
| tpr_at_5pct_fpr | 0.7481 | 0.5477 | 0.2005 |
| tpr_at_10pct_fpr | 0.8633 | 0.6537 | 0.2095 |
| fpr_real | 0.1256 | 0.1261 | 0.0006 |
| fnr_ai | 0.1053 | 0.3176 | 0.2123 |
| brier_score | 0.0595 | 0.1694 | 0.1099 |
| ece_10bin | 0.0347 | 0.1470 | 0.1123 |

### Train confusion matrix

- TN=6121 FP=879 FN=3682 TP=31287

### Test confusion matrix

- TN=6554 FP=946 FN=11905 TP=25583

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.7647 | 0.7647 | 0.7359 | 0.8175 | 0.8422 |
| SDXL | 15000 | 0.7915 | 0.7915 | 0.7727 | 0.8475 | 0.8723 |
| SD3 | 15000 | 0.7289 | 0.7289 | 0.6830 | 0.7822 | 0.8037 |
| DALL-E3 | 15000 | 0.8171 | 0.8171 | 0.8061 | 0.8927 | 0.9098 |
| Midjourney | 14988 | 0.7886 | 0.7886 | 0.7688 | 0.8681 | 0.8860 |
| Real | 7500 | 0.8739 | — | — | — | — |
| AI (all) | 37488 | 0.6824 | — | — | — | — |

## Efficiency

- Parameters: 1,518,881
- MACs: 72,152,064
- Latency (GPU batch): 0.306 ms/img
- End-to-end throughput: train 610 img/s, test 232 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_r256_f100.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_r256_f100.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_r256_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_r256_f100/plots/`, confusion matrices in `confusion_matrices/`
