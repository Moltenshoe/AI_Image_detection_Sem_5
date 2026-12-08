# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100`

- **Architecture:** `mobilenet_v3-large`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `256` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `9aa97b40217d22c6…`, compatibility key `ba045e84073495f9`)
- **Frozen threshold:** `0.938298` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 1.0000 | 0.9995 | 0.0005 |
| average_precision | 1.0000 | 0.9999 | 0.0001 |
| pr_auc_trapezoidal | 1.0000 | 0.9999 | 0.0001 |
| accuracy | 0.9952 | 0.9876 | 0.0076 |
| balanced_accuracy | 0.9969 | 0.9916 | 0.0053 |
| precision | 0.9999 | 0.9995 | 0.0004 |
| recall | 0.9944 | 0.9856 | 0.0088 |
| specificity | 0.9994 | 0.9976 | 0.0018 |
| f1_score | 0.9971 | 0.9925 | 0.0046 |
| tpr_at_1pct_fpr | 0.9987 | 0.9922 | 0.0066 |
| tpr_at_5pct_fpr | 0.9999 | 0.9997 | 0.0003 |
| tpr_at_10pct_fpr | 1.0000 | 0.9999 | 0.0001 |
| fpr_real | 0.0006 | 0.0024 | 0.0018 |
| fnr_ai | 0.0056 | 0.0144 | 0.0088 |
| brier_score | 0.0022 | 0.0076 | 0.0054 |
| ece_10bin | 0.0019 | 0.0071 | 0.0051 |

### Train confusion matrix

- TN=6996 FP=4 FN=197 TP=34772

### Test confusion matrix

- TN=7482 FP=18 FN=541 TP=36947

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9839 | 0.9839 | 0.9836 | 0.9992 | 0.9989 |
| SDXL | 15000 | 0.9951 | 0.9951 | 0.9951 | 0.9998 | 0.9997 |
| SD3 | 15000 | 0.9963 | 0.9963 | 0.9963 | 0.9998 | 0.9997 |
| DALL-E3 | 15000 | 0.9927 | 0.9927 | 0.9926 | 0.9993 | 0.9991 |
| Midjourney | 14988 | 0.9901 | 0.9901 | 0.9900 | 0.9994 | 0.9992 |
| Real | 7500 | 0.9976 | — | — | — | — |
| AI (all) | 37488 | 0.9856 | — | — | — | — |

## Efficiency

- Parameters: 4,203,745
- MACs: 287,462,528
- Latency (GPU batch): 0.936 ms/img
- End-to-end throughput: train 285 img/s, test 158 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100.parquet`, `test_predictions/rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100/plots/`, confusion matrices in `confusion_matrices/`
