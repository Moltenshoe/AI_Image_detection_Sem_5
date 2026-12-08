# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `256` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `69b0257d44577219…`, compatibility key `deefe032e9eab01c`)
- **Frozen threshold:** `0.894127` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9998 | 0.9975 | 0.0022 |
| average_precision | 0.9999 | 0.9993 | 0.0006 |
| pr_auc_trapezoidal | 0.9999 | 0.9994 | 0.0006 |
| accuracy | 0.9929 | 0.9825 | 0.0104 |
| balanced_accuracy | 0.9937 | 0.9815 | 0.0122 |
| precision | 0.9990 | 0.9959 | 0.0030 |
| recall | 0.9925 | 0.9830 | 0.0095 |
| specificity | 0.9949 | 0.9800 | 0.0149 |
| f1_score | 0.9957 | 0.9894 | 0.0063 |
| tpr_at_1pct_fpr | 0.9960 | 0.9644 | 0.0317 |
| tpr_at_5pct_fpr | 0.9998 | 0.9965 | 0.0033 |
| tpr_at_10pct_fpr | 1.0000 | 0.9994 | 0.0006 |
| fpr_real | 0.0051 | 0.0200 | 0.0149 |
| fnr_ai | 0.0075 | 0.0170 | 0.0095 |
| brier_score | 0.0040 | 0.0101 | 0.0061 |
| ece_10bin | 0.0024 | 0.0075 | 0.0051 |

### Train confusion matrix

- TN=6964 FP=36 FN=264 TP=34705

### Test confusion matrix

- TN=7350 FP=150 FN=638 TP=36850

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9829 | 0.9829 | 0.9829 | 0.9984 | 0.9979 |
| SDXL | 15000 | 0.9837 | 0.9837 | 0.9837 | 0.9976 | 0.9965 |
| SD3 | 15000 | 0.9783 | 0.9783 | 0.9782 | 0.9967 | 0.9954 |
| DALL-E3 | 15000 | 0.9823 | 0.9823 | 0.9823 | 0.9976 | 0.9970 |
| Midjourney | 14988 | 0.9804 | 0.9804 | 0.9804 | 0.9973 | 0.9964 |
| Real | 7500 | 0.9800 | — | — | — | — |
| AI (all) | 37488 | 0.9830 | — | — | — | — |

## Efficiency

- Parameters: 1,519,313
- MACs: 79,229,952
- Latency (GPU batch): 0.316 ms/img
- End-to-end throughput: train 348 img/s, test 177 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100/plots/`, confusion matrices in `confusion_matrices/`
