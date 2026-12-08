# RGB v2 Evaluation Report — `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25`

- **Architecture:** `mobilenet_v3-small`
- **Input:** `rgb_pid` (6ch, PiD s=0.2 after resize)
- **Resolution:** `256` | **train_fraction (training):** `0.25`
- **Checkpoint:** `best_checkpoint.pt` (sha256 `e92d6cdbf6872673…`, compatibility key `deefe032e9eab01c`)
- **Frozen threshold:** `0.966029` — provenance: `threshold_sel_2698` (criterion `balanced_accuracy`, n=2698, selection split `validation`)
- **Samples:** train=41969, test=44988 (deduplicated manifests)

## Metrics (frozen threshold; `pr_auc` = Average Precision)

| Metric | Train | Test | Abs diff |
|---|---:|---:|---:|
| roc_auc | 0.9913 | 0.9792 | 0.0121 |
| average_precision | 0.9980 | 0.9953 | 0.0027 |
| pr_auc_trapezoidal | 0.9980 | 0.9953 | 0.0027 |
| accuracy | 0.9636 | 0.9295 | 0.0340 |
| balanced_accuracy | 0.9555 | 0.9266 | 0.0288 |
| precision | 0.9884 | 0.9836 | 0.0048 |
| recall | 0.9676 | 0.9310 | 0.0366 |
| specificity | 0.9433 | 0.9223 | 0.0210 |
| f1_score | 0.9779 | 0.9566 | 0.0213 |
| tpr_at_1pct_fpr | 0.8210 | 0.6670 | 0.1540 |
| tpr_at_5pct_fpr | 0.9613 | 0.8948 | 0.0665 |
| tpr_at_10pct_fpr | 0.9867 | 0.9473 | 0.0394 |
| fpr_real | 0.0567 | 0.0777 | 0.0210 |
| fnr_ai | 0.0324 | 0.0690 | 0.0366 |
| brier_score | 0.0246 | 0.0470 | 0.0223 |
| ece_10bin | 0.0213 | 0.0439 | 0.0226 |

### Train confusion matrix

- TN=6603 FP=397 FN=1132 TP=33837

### Test confusion matrix

- TN=6917 FP=583 FN=2587 TP=34901

## Test per-generator (phase7-identical definitions)

| Subgroup | N | Accuracy | Balanced acc | F1 | ROC-AUC vs Real | PR-AUC (AP) vs Real |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 15000 | 0.9174 | 0.9174 | 0.9170 | 0.9743 | 0.9717 |
| SDXL | 15000 | 0.9434 | 0.9434 | 0.9446 | 0.9877 | 0.9875 |
| SD3 | 15000 | 0.9232 | 0.9232 | 0.9233 | 0.9775 | 0.9770 |
| DALL-E3 | 15000 | 0.9117 | 0.9117 | 0.9107 | 0.9700 | 0.9659 |
| Midjourney | 14988 | 0.9375 | 0.9375 | 0.9384 | 0.9867 | 0.9870 |
| Real | 7500 | 0.9223 | — | — | — | — |
| AI (all) | 37488 | 0.9310 | — | — | — | — |

## Efficiency

- Parameters: 1,519,313
- MACs: 79,229,952
- Latency (GPU batch): 0.316 ms/img
- End-to-end throughput: train 351 img/s, test 176 img/s (includes on-the-fly preprocessing)

## Files

- Train/test predictions: `train_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25.parquet`, `test_predictions/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25.parquet`
- Curves: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25/curves/` (ROC/PR CSV per split)
- Plots: `per_experiment/rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25/plots/`, confusion matrices in `confusion_matrices/`
