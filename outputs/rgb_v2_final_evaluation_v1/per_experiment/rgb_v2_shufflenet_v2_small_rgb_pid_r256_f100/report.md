# RGB v2 Evaluation Report — `rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100`

- **Architecture:** `shufflenet_v2-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `256` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `ced37cdc43f22133…`, compatibility key `d8b860228aa5c358`)
- **Frozen threshold:** `0.846155` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9996 | 0.9946 | 0.0049 |
| average_precision | 0.9999 | 0.9987 | 0.0011 |
| pr_auc_trapezoidal | 0.9999 | 0.9989 | 0.0010 |
| accuracy | 0.9912 | 0.9714 | 0.0198 |
| balanced_accuracy | 0.9920 | 0.9670 | 0.0249 |
| precision | 0.9986 | 0.9920 | 0.0067 |
| recall | 0.9908 | 0.9736 | 0.0172 |
| specificity | 0.9931 | 0.9605 | 0.0326 |
| f1_score | 0.9947 | 0.9827 | 0.0120 |
| tpr_at_1pct_fpr | 0.9941 | 0.9048 | 0.0893 |
| tpr_at_5pct_fpr | 0.9993 | 0.9814 | 0.0179 |
| tpr_at_10pct_fpr | 0.9998 | 0.9923 | 0.0075 |
| fpr_real | 0.0069 | 0.0395 | 0.0326 |
| fnr_ai | 0.0092 | 0.0264 | 0.0172 |
| brier_score | 0.0043 | 0.0197 | 0.0154 |
| ece_10bin | 0.0022 | 0.0169 | 0.0148 |

### Train confusion matrix

- TN=6952 FP=48 FN=323 TP=34646

### Test confusion matrix

- TN=7204 FP=296 FN=991 TP=36497

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9609 | 0.9609 | 0.9609 | 0.9930 | 0.9927 |
| SDXL | 15000 | 0.9672 | 0.9672 | 0.9674 | 0.9951 | 0.9945 |
| SD3 | 15000 | 0.9641 | 0.9641 | 0.9642 | 0.9936 | 0.9927 |
| DALL-E3 | 15000 | 0.9734 | 0.9734 | 0.9737 | 0.9963 | 0.9957 |
| Midjourney | 14988 | 0.9696 | 0.9696 | 0.9699 | 0.9953 | 0.9946 |
| Real | 7500 | 0.9605 | — | — | — | — |
| AI (all) | 37488 | 0.9736 | — | — | — | — |

## Efficiency

- Parameters: 343,465
- MACs: 62,147,584
- Latency (GPU batch): 0.278 ms/img
- End-to-end throughput: train 360 img/s, test 182 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100.parquet`, `test_predictions/rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100.parquet`
- Curves: `per_experiment/rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100/plots/`, confusion matrices in `confusion_matrices/`
