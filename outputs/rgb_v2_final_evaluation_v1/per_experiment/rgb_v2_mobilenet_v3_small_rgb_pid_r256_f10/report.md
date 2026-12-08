# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `256` | **train_fraction (training):** `0.1`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `5f8ecd1b612eedfc…`, compatibility key `deefe032e9eab01c`)
- **Frozen threshold:** `0.745247` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.5455 | 0.5322 | 0.0133 |
| average_precision | 0.8461 | 0.8432 | 0.0029 |
| pr_auc_trapezoidal | 0.8461 | 0.8431 | 0.0029 |
| accuracy | 0.7057 | 0.6011 | 0.1046 |
| balanced_accuracy | 0.5321 | 0.5238 | 0.0083 |
| precision | 0.8446 | 0.8438 | 0.0009 |
| recall | 0.7926 | 0.6398 | 0.1529 |
| specificity | 0.2716 | 0.4079 | 0.1363 |
| f1_score | 0.8178 | 0.7277 | 0.0901 |
| tpr_at_1pct_fpr | 0.0093 | 0.0057 | 0.0036 |
| tpr_at_5pct_fpr | 0.0496 | 0.0524 | 0.0029 |
| tpr_at_10pct_fpr | 0.1117 | 0.1096 | 0.0021 |
| fpr_real | 0.7284 | 0.5921 | 0.1363 |
| fnr_ai | 0.2074 | 0.3602 | 0.1529 |
| brier_score | 0.1467 | 0.1467 | 0.0000 |
| ece_10bin | 0.0879 | 0.0880 | 0.0001 |

### Train confusion matrix

- TN=1901 FP=5099 FN=7252 TP=27717

### Test confusion matrix

- TN=3059 FP=4441 FN=13505 TP=23983

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.5521 | 0.5521 | 0.6085 | 0.5502 | 0.5088 |
| SDXL | 15000 | 0.5189 | 0.5189 | 0.5670 | 0.5048 | 0.4861 |
| SD3 | 15000 | 0.5854 | 0.5854 | 0.6479 | 0.6568 | 0.6406 |
| DALL-E3 | 15000 | 0.5174 | 0.5174 | 0.5650 | 0.5114 | 0.4930 |
| Midjourney | 14988 | 0.4451 | 0.4451 | 0.4648 | 0.4378 | 0.4637 |
| Real | 7500 | 0.4079 | — | — | — | — |
| AI (all) | 37488 | 0.6398 | — | — | — | — |

## Efficiency

- Parameters: 1,519,313
- MACs: 79,229,952
- Latency (GPU batch): 0.315 ms/img
- End-to-end throughput: train 348 img/s, test 175 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10/plots/`, confusion matrices in `confusion_matrices/`
