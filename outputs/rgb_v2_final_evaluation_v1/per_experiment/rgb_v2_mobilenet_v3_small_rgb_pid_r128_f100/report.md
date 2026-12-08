# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `128` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `7e97007726ae7fdd…`, compatibility key `5a05153f62e3c0bb`)
- **Frozen threshold:** `0.952133` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9986 | 0.9827 | 0.0159 |
| average_precision | 0.9997 | 0.9962 | 0.0035 |
| pr_auc_trapezoidal | 0.9997 | 0.9962 | 0.0035 |
| accuracy | 0.9752 | 0.9253 | 0.0499 |
| balanced_accuracy | 0.9784 | 0.9227 | 0.0557 |
| precision | 0.9965 | 0.9828 | 0.0138 |
| recall | 0.9737 | 0.9266 | 0.0470 |
| specificity | 0.9831 | 0.9188 | 0.0643 |
| f1_score | 0.9850 | 0.9539 | 0.0311 |
| tpr_at_1pct_fpr | 0.9610 | 0.7617 | 0.1993 |
| tpr_at_5pct_fpr | 0.9947 | 0.8929 | 0.1018 |
| tpr_at_10pct_fpr | 0.9993 | 0.9452 | 0.0542 |
| fpr_real | 0.0169 | 0.0812 | 0.0643 |
| fnr_ai | 0.0263 | 0.0734 | 0.0470 |
| brier_score | 0.0107 | 0.0420 | 0.0313 |
| ece_10bin | 0.0064 | 0.0347 | 0.0284 |

### Train confusion matrix

- TN=6882 FP=118 FN=921 TP=34048

### Test confusion matrix

- TN=6891 FP=609 FN=2751 TP=34737

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.8934 | 0.8934 | 0.8906 | 0.9712 | 0.9709 |
| SDXL | 15000 | 0.9203 | 0.9203 | 0.9204 | 0.9845 | 0.9849 |
| SD3 | 15000 | 0.9161 | 0.9161 | 0.9158 | 0.9807 | 0.9808 |
| DALL-E3 | 15000 | 0.9440 | 0.9440 | 0.9454 | 0.9879 | 0.9874 |
| Midjourney | 14988 | 0.9398 | 0.9398 | 0.9410 | 0.9892 | 0.9887 |
| Real | 7500 | 0.9188 | — | — | — | — |
| AI (all) | 37488 | 0.9266 | — | — | — | — |

## Efficiency

- Parameters: 1,519,313
- MACs: 20,594,688
- Latency (GPU batch): 0.203 ms/img
- End-to-end throughput: train 940 img/s, test 263 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100/plots/`, confusion matrices in `confusion_matrices/`
