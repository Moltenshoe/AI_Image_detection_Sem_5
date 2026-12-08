# RGB v2 Evaluation Report — `rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100`

- **Architecture:** `shufflenet_v2-large`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `256` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `ae02dc61c81e9eab…`, compatibility key `7062ae4eeb246550`)
- **Frozen threshold:** `0.936331` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9996 | 0.9972 | 0.0025 |
| average_precision | 0.9999 | 0.9993 | 0.0006 |
| pr_auc_trapezoidal | 0.9999 | 0.9994 | 0.0005 |
| accuracy | 0.9908 | 0.9767 | 0.0140 |
| balanced_accuracy | 0.9916 | 0.9760 | 0.0156 |
| precision | 0.9986 | 0.9949 | 0.0037 |
| recall | 0.9903 | 0.9771 | 0.0132 |
| specificity | 0.9929 | 0.9748 | 0.0181 |
| f1_score | 0.9944 | 0.9859 | 0.0085 |
| tpr_at_1pct_fpr | 0.9924 | 0.9358 | 0.0566 |
| tpr_at_5pct_fpr | 0.9998 | 0.9931 | 0.0067 |
| tpr_at_10pct_fpr | 1.0000 | 0.9991 | 0.0008 |
| fpr_real | 0.0071 | 0.0252 | 0.0181 |
| fnr_ai | 0.0097 | 0.0229 | 0.0132 |
| brier_score | 0.0042 | 0.0116 | 0.0074 |
| ece_10bin | 0.0019 | 0.0088 | 0.0068 |

### Train confusion matrix

- TN=6950 FP=50 FN=338 TP=34631

### Test confusion matrix

- TN=7311 FP=189 FN=858 TP=36630

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9774 | 0.9774 | 0.9775 | 0.9977 | 0.9972 |
| SDXL | 15000 | 0.9723 | 0.9723 | 0.9722 | 0.9965 | 0.9960 |
| SD3 | 15000 | 0.9656 | 0.9656 | 0.9653 | 0.9956 | 0.9949 |
| DALL-E3 | 15000 | 0.9841 | 0.9841 | 0.9843 | 0.9983 | 0.9977 |
| Midjourney | 14988 | 0.9804 | 0.9804 | 0.9805 | 0.9977 | 0.9968 |
| Real | 7500 | 0.9748 | — | — | — | — |
| AI (all) | 37488 | 0.9771 | — | — | — | — |

## Efficiency

- Parameters: 2,480,297
- MACs: 395,578,368
- Latency (GPU batch): 0.626 ms/img
- End-to-end throughput: train 315 img/s, test 166 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100.parquet`, `test_predictions/rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100.parquet`
- Curves: `per_experiment/rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100/plots/`, confusion matrices in `confusion_matrices/`
