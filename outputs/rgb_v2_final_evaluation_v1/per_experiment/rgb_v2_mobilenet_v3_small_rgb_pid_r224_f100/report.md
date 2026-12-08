# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `224` | **train_fraction (training):** `1.0`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `61af5483c42454de…`, compatibility key `c285cba0189b69bd`)
- **Frozen threshold:** `0.993964` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9997 | 0.9954 | 0.0043 |
| average_precision | 0.9999 | 0.9990 | 0.0009 |
| pr_auc_trapezoidal | 0.9999 | 0.9990 | 0.0009 |
| accuracy | 0.9763 | 0.9402 | 0.0361 |
| balanced_accuracy | 0.9854 | 0.9576 | 0.0278 |
| precision | 0.9998 | 0.9965 | 0.0033 |
| recall | 0.9717 | 0.9314 | 0.0403 |
| specificity | 0.9991 | 0.9837 | 0.0154 |
| f1_score | 0.9856 | 0.9629 | 0.0227 |
| tpr_at_1pct_fpr | 0.9940 | 0.9067 | 0.0872 |
| tpr_at_5pct_fpr | 0.9989 | 0.9782 | 0.0207 |
| tpr_at_10pct_fpr | 0.9996 | 0.9925 | 0.0071 |
| fpr_real | 0.0009 | 0.0163 | 0.0154 |
| fnr_ai | 0.0283 | 0.0686 | 0.0403 |
| brier_score | 0.0056 | 0.0189 | 0.0133 |
| ece_10bin | 0.0047 | 0.0156 | 0.0109 |

### Train confusion matrix

- TN=6994 FP=6 FN=989 TP=33980

### Test confusion matrix

- TN=7378 FP=122 FN=2570 TP=34918

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9566 | 0.9566 | 0.9554 | 0.9958 | 0.9958 |
| SDXL | 15000 | 0.9557 | 0.9557 | 0.9545 | 0.9954 | 0.9955 |
| SD3 | 15000 | 0.9379 | 0.9379 | 0.9350 | 0.9925 | 0.9927 |
| DALL-E3 | 15000 | 0.9701 | 0.9701 | 0.9697 | 0.9966 | 0.9966 |
| Midjourney | 14988 | 0.9676 | 0.9676 | 0.9670 | 0.9967 | 0.9967 |
| Real | 7500 | 0.9837 | — | — | — | — |
| AI (all) | 37488 | 0.9314 | — | — | — | — |

## Efficiency

- Parameters: 1,519,313
- MACs: 60,906,432
- Latency (GPU batch): 0.272 ms/img
- End-to-end throughput: train 380 img/s, test 184 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100/plots/`, confusion matrices in `confusion_matrices/`
