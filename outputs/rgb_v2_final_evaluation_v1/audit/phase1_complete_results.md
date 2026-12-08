# RGB v2 — Phase 1 Complete Results & Independent Verification

- **Generated:** 2026-12-08T01:03:06+0530
- **Mode:** read-only audit. No existing artifact was modified; nothing outside `audit/` was written.
- **Sources read:** `train_results.csv`, `test_results.csv`, `train_vs_validation_vs_test.csv`, `generator_metrics.csv`, `evaluation_summary.json`, 11× `per_experiment/*/metrics.json` + `report.md`, `prediction_integrity.json`, `integrity_context.json`, `integrity_report.md`, `verification.json`, 22 evaluation prediction Parquets (train/test), 11 training-time `validation_predictions.parquet`, deduplicated manifests.
- **Independent recomputation:** direct numpy/sklearn formulas (NOT the project's metric module), positive class = `label_a` 1 (AI), score = sigmoid probability of AI, decision = `score >= frozen_threshold`.

## 0. Recovered evaluation summary (from files)

- Evaluation summary: {'requested': 11, 'completed': 11, 'failed': 0} | populations train 41,969 / validation 8,991 / test 44,988.
- Prediction integrity status: **ok**; verification checks: 8/8 ok.
- Threshold policy (stored): frozen threshold_sel thresholds reused verbatim; never recomputed.

## 1. Complete model comparison (11 models × TRAIN / VALIDATION / TEST)

VALIDATION rows are recomputed by this audit from each experiment's stored `validation_predictions.parquet` (8,991 samples, full three-way validation set) at the frozen threshold; the training-time stored validation metrics match these recomputations (section 5).

### 1.1 Classification metrics — TEST (frozen thresholds)

| Model | Accuracy | BalancedAcc | Precision | Recall | Specificity | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.7143 | 0.7781 | 0.9643 | 0.6824 | 0.8739 | 0.7993 | 0.1261 | 0.3176 |
| `mns-pid-r256-f100` | 0.9825 | 0.9815 | 0.9959 | 0.9830 | 0.9800 | 0.9894 | 0.0200 | 0.0170 |
| `mnl-pid-r256-f100` | 0.9876 | 0.9916 | 0.9995 | 0.9856 | 0.9976 | 0.9925 | 0.0024 | 0.0144 |
| `sns-pid-r256-f100` | 0.9714 | 0.9670 | 0.9920 | 0.9736 | 0.9605 | 0.9827 | 0.0395 | 0.0264 |
| `snl-pid-r256-f100` | 0.9767 | 0.9760 | 0.9949 | 0.9771 | 0.9748 | 0.9859 | 0.0252 | 0.0229 |
| `mns-pid-r128-f100` | 0.9253 | 0.9227 | 0.9828 | 0.9266 | 0.9188 | 0.9539 | 0.0812 | 0.0734 |
| `mns-pid-r192-f100` | 0.9497 | 0.9555 | 0.9925 | 0.9468 | 0.9641 | 0.9691 | 0.0359 | 0.0532 |
| `mns-pid-r224-f100` | 0.9402 | 0.9576 | 0.9965 | 0.9314 | 0.9837 | 0.9629 | 0.0163 | 0.0686 |
| `mns-pid-r256-f10` | 0.6011 | 0.5238 | 0.8438 | 0.6398 | 0.4079 | 0.7277 | 0.5921 | 0.3602 |
| `mns-pid-r256-f25` | 0.9295 | 0.9266 | 0.9836 | 0.9310 | 0.9223 | 0.9566 | 0.0777 | 0.0690 |
| `mns-pid-r256-f50` | 0.9720 | 0.9585 | 0.9876 | 0.9787 | 0.9384 | 0.9831 | 0.0616 | 0.0213 |

### 1.2 Ranking metrics — TEST (frozen thresholds)

| Model | ROC-AUC | AP | PR-AUC(trapz) |
|---|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.8416 | 0.9645 | 0.9645 |
| `mns-pid-r256-f100` | 0.9975 | 0.9993 | 0.9994 |
| `mnl-pid-r256-f100` | 0.9995 | 0.9999 | 0.9999 |
| `sns-pid-r256-f100` | 0.9946 | 0.9987 | 0.9989 |
| `snl-pid-r256-f100` | 0.9972 | 0.9993 | 0.9994 |
| `mns-pid-r128-f100` | 0.9827 | 0.9962 | 0.9962 |
| `mns-pid-r192-f100` | 0.9922 | 0.9982 | 0.9982 |
| `mns-pid-r224-f100` | 0.9954 | 0.9990 | 0.9990 |
| `mns-pid-r256-f10` | 0.5322 | 0.8432 | 0.8431 |
| `mns-pid-r256-f25` | 0.9792 | 0.9953 | 0.9953 |
| `mns-pid-r256-f50` | 0.9939 | 0.9986 | 0.9986 |

### 1.3 Operating-point metrics — TEST (frozen thresholds)

| Model | TPR@1%FPR | TPR@5%FPR | TPR@10%FPR | FPR@thr |
|---|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.3201 | 0.5477 | 0.6537 | 0.1261 |
| `mns-pid-r256-f100` | 0.9644 | 0.9965 | 0.9994 | 0.0200 |
| `mnl-pid-r256-f100` | 0.9922 | 0.9997 | 0.9999 | 0.0024 |
| `sns-pid-r256-f100` | 0.9048 | 0.9814 | 0.9923 | 0.0395 |
| `snl-pid-r256-f100` | 0.9358 | 0.9931 | 0.9991 | 0.0252 |
| `mns-pid-r128-f100` | 0.7617 | 0.8929 | 0.9452 | 0.0812 |
| `mns-pid-r192-f100` | 0.8651 | 0.9637 | 0.9858 | 0.0359 |
| `mns-pid-r224-f100` | 0.9067 | 0.9782 | 0.9925 | 0.0163 |
| `mns-pid-r256-f10` | 0.0057 | 0.0524 | 0.1096 | 0.5921 |
| `mns-pid-r256-f25` | 0.6670 | 0.8948 | 0.9473 | 0.0777 |
| `mns-pid-r256-f50` | 0.8733 | 0.9686 | 0.9934 | 0.0616 |

### 1.4 Calibration metrics — TEST (frozen thresholds)

| Model | Brier | ECE(10bin) |
|---|---:|---:|
| `mns-rgb-r256-f100` | 0.1694 | 0.1470 |
| `mns-pid-r256-f100` | 0.0101 | 0.0075 |
| `mnl-pid-r256-f100` | 0.0076 | 0.0071 |
| `sns-pid-r256-f100` | 0.0197 | 0.0169 |
| `snl-pid-r256-f100` | 0.0116 | 0.0088 |
| `mns-pid-r128-f100` | 0.0420 | 0.0347 |
| `mns-pid-r192-f100` | 0.0254 | 0.0217 |
| `mns-pid-r224-f100` | 0.0189 | 0.0156 |
| `mns-pid-r256-f10` | 0.1467 | 0.0880 |
| `mns-pid-r256-f25` | 0.0470 | 0.0439 |
| `mns-pid-r256-f50` | 0.0196 | 0.0166 |

### 1.1 Classification metrics — TRAIN (frozen thresholds)

| Model | Accuracy | BalancedAcc | Precision | Recall | Specificity | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.8913 | 0.8846 | 0.9727 | 0.8947 | 0.8744 | 0.9321 | 0.1256 | 0.1053 |
| `mns-pid-r256-f100` | 0.9929 | 0.9937 | 0.9990 | 0.9925 | 0.9949 | 0.9957 | 0.0051 | 0.0075 |
| `mnl-pid-r256-f100` | 0.9952 | 0.9969 | 0.9999 | 0.9944 | 0.9994 | 0.9971 | 0.0006 | 0.0056 |
| `sns-pid-r256-f100` | 0.9912 | 0.9920 | 0.9986 | 0.9908 | 0.9931 | 0.9947 | 0.0069 | 0.0092 |
| `snl-pid-r256-f100` | 0.9908 | 0.9916 | 0.9986 | 0.9903 | 0.9929 | 0.9944 | 0.0071 | 0.0097 |
| `mns-pid-r128-f100` | 0.9752 | 0.9784 | 0.9965 | 0.9737 | 0.9831 | 0.9850 | 0.0169 | 0.0263 |
| `mns-pid-r192-f100` | 0.9767 | 0.9819 | 0.9979 | 0.9741 | 0.9897 | 0.9859 | 0.0103 | 0.0259 |
| `mns-pid-r224-f100` | 0.9763 | 0.9854 | 0.9998 | 0.9717 | 0.9991 | 0.9856 | 0.0009 | 0.0283 |
| `mns-pid-r256-f10` | 0.7057 | 0.5321 | 0.8446 | 0.7926 | 0.2716 | 0.8178 | 0.7284 | 0.2074 |
| `mns-pid-r256-f25` | 0.9636 | 0.9555 | 0.9884 | 0.9676 | 0.9433 | 0.9779 | 0.0567 | 0.0324 |
| `mns-pid-r256-f50` | 0.9867 | 0.9808 | 0.9944 | 0.9897 | 0.9720 | 0.9920 | 0.0280 | 0.0103 |

### 1.2 Ranking metrics — TRAIN (frozen thresholds)

| Model | ROC-AUC | AP | PR-AUC(trapz) |
|---|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.9523 | 0.9887 | 0.9887 |
| `mns-pid-r256-f100` | 0.9998 | 0.9999 | 0.9999 |
| `mnl-pid-r256-f100` | 1.0000 | 1.0000 | 1.0000 |
| `sns-pid-r256-f100` | 0.9996 | 0.9999 | 0.9999 |
| `snl-pid-r256-f100` | 0.9996 | 0.9999 | 0.9999 |
| `mns-pid-r128-f100` | 0.9986 | 0.9997 | 0.9997 |
| `mns-pid-r192-f100` | 0.9988 | 0.9997 | 0.9997 |
| `mns-pid-r224-f100` | 0.9997 | 0.9999 | 0.9999 |
| `mns-pid-r256-f10` | 0.5455 | 0.8461 | 0.8461 |
| `mns-pid-r256-f25` | 0.9913 | 0.9980 | 0.9980 |
| `mns-pid-r256-f50` | 0.9980 | 0.9995 | 0.9995 |

### 1.3 Operating-point metrics — TRAIN (frozen thresholds)

| Model | TPR@1%FPR | TPR@5%FPR | TPR@10%FPR | FPR@thr |
|---|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.4364 | 0.7481 | 0.8633 | 0.1256 |
| `mns-pid-r256-f100` | 0.9960 | 0.9998 | 1.0000 | 0.0051 |
| `mnl-pid-r256-f100` | 0.9987 | 0.9999 | 1.0000 | 0.0006 |
| `sns-pid-r256-f100` | 0.9941 | 0.9993 | 0.9998 | 0.0069 |
| `snl-pid-r256-f100` | 0.9924 | 0.9998 | 1.0000 | 0.0071 |
| `mns-pid-r128-f100` | 0.9610 | 0.9947 | 0.9993 | 0.0169 |
| `mns-pid-r192-f100` | 0.9734 | 0.9962 | 0.9991 | 0.0103 |
| `mns-pid-r224-f100` | 0.9940 | 0.9989 | 0.9996 | 0.0009 |
| `mns-pid-r256-f10` | 0.0093 | 0.0496 | 0.1117 | 0.7284 |
| `mns-pid-r256-f25` | 0.8210 | 0.9613 | 0.9867 | 0.0567 |
| `mns-pid-r256-f50` | 0.9548 | 0.9972 | 0.9993 | 0.0280 |

### 1.4 Calibration metrics — TRAIN (frozen thresholds)

| Model | Brier | ECE(10bin) |
|---|---:|---:|
| `mns-rgb-r256-f100` | 0.0595 | 0.0347 |
| `mns-pid-r256-f100` | 0.0040 | 0.0024 |
| `mnl-pid-r256-f100` | 0.0022 | 0.0019 |
| `sns-pid-r256-f100` | 0.0043 | 0.0022 |
| `snl-pid-r256-f100` | 0.0042 | 0.0019 |
| `mns-pid-r128-f100` | 0.0107 | 0.0064 |
| `mns-pid-r192-f100` | 0.0093 | 0.0068 |
| `mns-pid-r224-f100` | 0.0056 | 0.0047 |
| `mns-pid-r256-f10` | 0.1467 | 0.0879 |
| `mns-pid-r256-f25` | 0.0246 | 0.0213 |
| `mns-pid-r256-f50` | 0.0088 | 0.0065 |

### 1.1 Classification metrics — VALIDATION (frozen thresholds)

| Model | Accuracy | BalancedAcc | Precision | Recall | Specificity | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.8660 | 0.8460 | 0.9596 | 0.8760 | 0.8160 | 0.9159 | 0.1840 | 0.1240 |
| `mns-pid-r256-f100` | 0.9869 | 0.9863 | 0.9970 | 0.9872 | 0.9853 | 0.9921 | 0.0147 | 0.0128 |
| `mnl-pid-r256-f100` | 0.9933 | 0.9947 | 0.9993 | 0.9927 | 0.9967 | 0.9960 | 0.0033 | 0.0073 |
| `sns-pid-r256-f100` | 0.9841 | 0.9782 | 0.9938 | 0.9871 | 0.9693 | 0.9904 | 0.0307 | 0.0129 |
| `snl-pid-r256-f100` | 0.9862 | 0.9824 | 0.9953 | 0.9881 | 0.9767 | 0.9917 | 0.0233 | 0.0119 |
| `mns-pid-r128-f100` | 0.9611 | 0.9542 | 0.9885 | 0.9645 | 0.9440 | 0.9764 | 0.0560 | 0.0355 |
| `mns-pid-r192-f100` | 0.9661 | 0.9692 | 0.9946 | 0.9645 | 0.9740 | 0.9793 | 0.0260 | 0.0355 |
| `mns-pid-r224-f100` | 0.9676 | 0.9747 | 0.9970 | 0.9641 | 0.9853 | 0.9803 | 0.0147 | 0.0359 |
| `mns-pid-r256-f10` | 0.7132 | 0.5290 | 0.8433 | 0.8054 | 0.2527 | 0.8239 | 0.7473 | 0.1946 |
| `mns-pid-r256-f25` | 0.9544 | 0.9473 | 0.9869 | 0.9579 | 0.9367 | 0.9722 | 0.0633 | 0.0421 |
| `mns-pid-r256-f50` | 0.9824 | 0.9697 | 0.9901 | 0.9888 | 0.9507 | 0.9894 | 0.0493 | 0.0112 |

### 1.2 Ranking metrics — VALIDATION (frozen thresholds)

| Model | ROC-AUC | AP | PR-AUC(trapz) |
|---|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.9220 | 0.9812 | 0.9812 |
| `mns-pid-r256-f100` | 0.9981 | 0.9994 | 0.9994 |
| `mnl-pid-r256-f100` | 0.9991 | 0.9997 | 0.9998 |
| `sns-pid-r256-f100` | 0.9981 | 0.9995 | 0.9996 |
| `snl-pid-r256-f100` | 0.9989 | 0.9998 | 0.9998 |
| `mns-pid-r128-f100` | 0.9921 | 0.9982 | 0.9982 |
| `mns-pid-r192-f100` | 0.9957 | 0.9991 | 0.9991 |
| `mns-pid-r224-f100` | 0.9977 | 0.9995 | 0.9995 |
| `mns-pid-r256-f10` | 0.5406 | 0.8449 | 0.8448 |
| `mns-pid-r256-f25` | 0.9881 | 0.9974 | 0.9974 |
| `mns-pid-r256-f50` | 0.9968 | 0.9993 | 0.9993 |

### 1.3 Operating-point metrics — VALIDATION (frozen thresholds)

| Model | TPR@1%FPR | TPR@5%FPR | TPR@10%FPR | FPR@thr |
|---|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.3679 | 0.6368 | 0.7629 | 0.1840 |
| `mns-pid-r256-f100` | 0.9817 | 0.9980 | 0.9997 | 0.0147 |
| `mnl-pid-r256-f100` | 0.9969 | 0.9997 | 0.9999 | 0.0033 |
| `sns-pid-r256-f100` | 0.9592 | 0.9967 | 0.9995 | 0.0307 |
| `snl-pid-r256-f100` | 0.9744 | 0.9977 | 0.9997 | 0.0233 |
| `mns-pid-r128-f100` | 0.8590 | 0.9571 | 0.9863 | 0.0560 |
| `mns-pid-r192-f100` | 0.9226 | 0.9826 | 0.9952 | 0.0260 |
| `mns-pid-r224-f100` | 0.9531 | 0.9904 | 0.9961 | 0.0147 |
| `mns-pid-r256-f10` | 0.0067 | 0.0519 | 0.1161 | 0.7473 |
| `mns-pid-r256-f25` | 0.7820 | 0.9417 | 0.9758 | 0.0633 |
| `mns-pid-r256-f50` | 0.9219 | 0.9892 | 0.9979 | 0.0493 |

### 1.4 Calibration metrics — VALIDATION (frozen thresholds)

| Model | Brier | ECE(10bin) |
|---|---:|---:|
| `mns-rgb-r256-f100` | 0.0790 | 0.0519 |
| `mns-pid-r256-f100` | 0.0075 | 0.0054 |
| `mnl-pid-r256-f100` | 0.0036 | 0.0033 |
| `sns-pid-r256-f100` | 0.0096 | 0.0076 |
| `snl-pid-r256-f100` | 0.0080 | 0.0060 |
| `mns-pid-r128-f100` | 0.0231 | 0.0178 |
| `mns-pid-r192-f100` | 0.0166 | 0.0136 |
| `mns-pid-r224-f100` | 0.0149 | 0.0137 |
| `mns-pid-r256-f10` | 0.1467 | 0.0879 |
| `mns-pid-r256-f25` | 0.0308 | 0.0274 |
| `mns-pid-r256-f50` | 0.0134 | 0.0113 |

### 1.5 Confusion matrices (numerical; rows=real predicted columns, ordering [[TN,FP],[FN,TP]])

| Model | split | TN | FP | FN | TP | n_real | n_ai |
|---|---|---:|---:|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | train | 6,121 | 879 | 3,682 | 31,287 | 7,000 | 34,969 |
| `mns-rgb-r256-f100` | validation | 1,224 | 276 | 929 | 6,562 | 1,500 | 7,491 |
| `mns-rgb-r256-f100` | test | 6,554 | 946 | 11,905 | 25,583 | 7,500 | 37,488 |
| `mns-pid-r256-f100` | train | 6,964 | 36 | 264 | 34,705 | 7,000 | 34,969 |
| `mns-pid-r256-f100` | validation | 1,478 | 22 | 96 | 7,395 | 1,500 | 7,491 |
| `mns-pid-r256-f100` | test | 7,350 | 150 | 638 | 36,850 | 7,500 | 37,488 |
| `mnl-pid-r256-f100` | train | 6,996 | 4 | 197 | 34,772 | 7,000 | 34,969 |
| `mnl-pid-r256-f100` | validation | 1,495 | 5 | 55 | 7,436 | 1,500 | 7,491 |
| `mnl-pid-r256-f100` | test | 7,482 | 18 | 541 | 36,947 | 7,500 | 37,488 |
| `sns-pid-r256-f100` | train | 6,952 | 48 | 323 | 34,646 | 7,000 | 34,969 |
| `sns-pid-r256-f100` | validation | 1,454 | 46 | 97 | 7,394 | 1,500 | 7,491 |
| `sns-pid-r256-f100` | test | 7,204 | 296 | 991 | 36,497 | 7,500 | 37,488 |
| `snl-pid-r256-f100` | train | 6,950 | 50 | 338 | 34,631 | 7,000 | 34,969 |
| `snl-pid-r256-f100` | validation | 1,465 | 35 | 89 | 7,402 | 1,500 | 7,491 |
| `snl-pid-r256-f100` | test | 7,311 | 189 | 858 | 36,630 | 7,500 | 37,488 |
| `mns-pid-r128-f100` | train | 6,882 | 118 | 921 | 34,048 | 7,000 | 34,969 |
| `mns-pid-r128-f100` | validation | 1,416 | 84 | 266 | 7,225 | 1,500 | 7,491 |
| `mns-pid-r128-f100` | test | 6,891 | 609 | 2,751 | 34,737 | 7,500 | 37,488 |
| `mns-pid-r192-f100` | train | 6,928 | 72 | 905 | 34,064 | 7,000 | 34,969 |
| `mns-pid-r192-f100` | validation | 1,461 | 39 | 266 | 7,225 | 1,500 | 7,491 |
| `mns-pid-r192-f100` | test | 7,231 | 269 | 1,995 | 35,493 | 7,500 | 37,488 |
| `mns-pid-r224-f100` | train | 6,994 | 6 | 989 | 33,980 | 7,000 | 34,969 |
| `mns-pid-r224-f100` | validation | 1,478 | 22 | 269 | 7,222 | 1,500 | 7,491 |
| `mns-pid-r224-f100` | test | 7,378 | 122 | 2,570 | 34,918 | 7,500 | 37,488 |
| `mns-pid-r256-f10` | train | 1,901 | 5,099 | 7,252 | 27,717 | 7,000 | 34,969 |
| `mns-pid-r256-f10` | validation | 379 | 1,121 | 1,458 | 6,033 | 1,500 | 7,491 |
| `mns-pid-r256-f10` | test | 3,059 | 4,441 | 13,505 | 23,983 | 7,500 | 37,488 |
| `mns-pid-r256-f25` | train | 6,603 | 397 | 1,132 | 33,837 | 7,000 | 34,969 |
| `mns-pid-r256-f25` | validation | 1,405 | 95 | 315 | 7,176 | 1,500 | 7,491 |
| `mns-pid-r256-f25` | test | 6,917 | 583 | 2,587 | 34,901 | 7,500 | 37,488 |
| `mns-pid-r256-f50` | train | 6,804 | 196 | 361 | 34,608 | 7,000 | 34,969 |
| `mns-pid-r256-f50` | validation | 1,426 | 74 | 84 | 7,407 | 1,500 | 7,491 |
| `mns-pid-r256-f50` | test | 7,038 | 462 | 799 | 36,689 | 7,500 | 37,488 |

### 1.6 Context: thresholds, counts, parameters, compute, latency

| Model | Threshold | Partition | Train n | Val n | Test n | Params | MACs | FLOPs | ms/img | model img/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | 0.932657 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,518,881 | 72,152,064 | 144,304,128 | 0.306 | 3262 |
| `mns-pid-r256-f100` | 0.894127 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,519,313 | 79,229,952 | 158,459,904 | 0.316 | 3167 |
| `mnl-pid-r256-f100` | 0.938298 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 4,203,745 | 287,462,528 | 574,925,056 | 0.936 | 1068 |
| `sns-pid-r256-f100` | 0.846155 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 343,465 | 62,147,584 | 124,295,168 | 0.278 | 3602 |
| `snl-pid-r256-f100` | 0.936331 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 2,480,297 | 395,578,368 | 791,156,736 | 0.626 | 1597 |
| `mns-pid-r128-f100` | 0.952133 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,519,313 | 20,594,688 | 41,189,376 | 0.203 | 4930 |
| `mns-pid-r192-f100` | 0.979818 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,519,313 | 45,026,048 | 90,052,096 | 0.230 | 4341 |
| `mns-pid-r224-f100` | 0.993964 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,519,313 | 60,906,432 | 121,812,864 | 0.272 | 3676 |
| `mns-pid-r256-f10` | 0.745247 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,519,313 | 79,229,952 | 158,459,904 | 0.315 | 3174 |
| `mns-pid-r256-f25` | 0.966029 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,519,313 | 79,229,952 | 158,459,904 | 0.316 | 3164 |
| `mns-pid-r256-f50` | 0.900643 | threshold_sel_2698 | 41,969 | 8,991 | 44,988 | 1,519,313 | 79,229,952 | 158,459,904 | 0.315 | 3179 |

## 2. Generator-wise TEST results (forensic pooled-vs-Real definitions; counts are exact)

Definitions (identical to the forensic phase-7 evaluation): for each generator G, the row pools all Real test images with G's images — TN/FP are Real-image outcomes, FN/TP are G-image outcomes; precision/F1/ROC-AUC/AP are the pooled-vs-Real values. Per-generator precision/F1 in isolation are mathematically undefined (no negatives inside a single generator) — the pooled definition is the applicable one. Real-image performance is given separately (TN/FP, specificity).

| Model | Subgroup | N | TN | FP | FN | TP | Recall(G) | Precision(pooled) | F1(pooled) | ROC-AUC(G vs Real) | AP(G vs Real) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | Real | 7,500 | 6,554 | 946 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-rgb-r256-f100` | SD2.1 | 15,000 | 6,554 | 946 | 2,583 | 4,917 | 0.6556 | 0.8386 | 0.7359 | 0.8175 | 0.8422 |
| `mns-rgb-r256-f100` | SDXL | 15,000 | 6,554 | 946 | 2,182 | 5,318 | 0.7091 | 0.8490 | 0.7727 | 0.8475 | 0.8723 |
| `mns-rgb-r256-f100` | SD3 | 15,000 | 6,554 | 946 | 3,120 | 4,380 | 0.5840 | 0.8224 | 0.6830 | 0.7822 | 0.8037 |
| `mns-rgb-r256-f100` | DALL-E3 | 15,000 | 6,554 | 946 | 1,798 | 5,702 | 0.7603 | 0.8577 | 0.8061 | 0.8927 | 0.9098 |
| `mns-rgb-r256-f100` | Midjourney | 14,988 | 6,554 | 946 | 2,222 | 5,266 | 0.7033 | 0.8477 | 0.7688 | 0.8681 | 0.8860 |
| `mns-pid-r256-f100` | Real | 7,500 | 7,350 | 150 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-pid-r256-f100` | SD2.1 | 15,000 | 7,350 | 150 | 107 | 7,393 | 0.9857 | 0.9801 | 0.9829 | 0.9984 | 0.9979 |
| `mns-pid-r256-f100` | SDXL | 15,000 | 7,350 | 150 | 95 | 7,405 | 0.9873 | 0.9801 | 0.9837 | 0.9976 | 0.9965 |
| `mns-pid-r256-f100` | SD3 | 15,000 | 7,350 | 150 | 176 | 7,324 | 0.9765 | 0.9799 | 0.9782 | 0.9967 | 0.9954 |
| `mns-pid-r256-f100` | DALL-E3 | 15,000 | 7,350 | 150 | 116 | 7,384 | 0.9845 | 0.9801 | 0.9823 | 0.9976 | 0.9970 |
| `mns-pid-r256-f100` | Midjourney | 14,988 | 7,350 | 150 | 144 | 7,344 | 0.9808 | 0.9800 | 0.9804 | 0.9973 | 0.9964 |
| `mnl-pid-r256-f100` | Real | 7,500 | 7,482 | 18 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mnl-pid-r256-f100` | SD2.1 | 15,000 | 7,482 | 18 | 224 | 7,276 | 0.9701 | 0.9975 | 0.9836 | 0.9992 | 0.9989 |
| `mnl-pid-r256-f100` | SDXL | 15,000 | 7,482 | 18 | 56 | 7,444 | 0.9925 | 0.9976 | 0.9951 | 0.9998 | 0.9997 |
| `mnl-pid-r256-f100` | SD3 | 15,000 | 7,482 | 18 | 38 | 7,462 | 0.9949 | 0.9976 | 0.9963 | 0.9998 | 0.9997 |
| `mnl-pid-r256-f100` | DALL-E3 | 15,000 | 7,482 | 18 | 92 | 7,408 | 0.9877 | 0.9976 | 0.9926 | 0.9993 | 0.9991 |
| `mnl-pid-r256-f100` | Midjourney | 14,988 | 7,482 | 18 | 131 | 7,357 | 0.9825 | 0.9976 | 0.9900 | 0.9994 | 0.9992 |
| `sns-pid-r256-f100` | Real | 7,500 | 7,204 | 296 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `sns-pid-r256-f100` | SD2.1 | 15,000 | 7,204 | 296 | 290 | 7,210 | 0.9613 | 0.9606 | 0.9609 | 0.9930 | 0.9927 |
| `sns-pid-r256-f100` | SDXL | 15,000 | 7,204 | 296 | 196 | 7,304 | 0.9739 | 0.9611 | 0.9674 | 0.9951 | 0.9945 |
| `sns-pid-r256-f100` | SD3 | 15,000 | 7,204 | 296 | 243 | 7,257 | 0.9676 | 0.9608 | 0.9642 | 0.9936 | 0.9927 |
| `sns-pid-r256-f100` | DALL-E3 | 15,000 | 7,204 | 296 | 103 | 7,397 | 0.9863 | 0.9615 | 0.9737 | 0.9963 | 0.9957 |
| `sns-pid-r256-f100` | Midjourney | 14,988 | 7,204 | 296 | 159 | 7,329 | 0.9788 | 0.9612 | 0.9699 | 0.9953 | 0.9946 |
| `snl-pid-r256-f100` | Real | 7,500 | 7,311 | 189 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `snl-pid-r256-f100` | SD2.1 | 15,000 | 7,311 | 189 | 150 | 7,350 | 0.9800 | 0.9749 | 0.9775 | 0.9977 | 0.9972 |
| `snl-pid-r256-f100` | SDXL | 15,000 | 7,311 | 189 | 227 | 7,273 | 0.9697 | 0.9747 | 0.9722 | 0.9965 | 0.9960 |
| `snl-pid-r256-f100` | SD3 | 15,000 | 7,311 | 189 | 327 | 7,173 | 0.9564 | 0.9743 | 0.9653 | 0.9956 | 0.9949 |
| `snl-pid-r256-f100` | DALL-E3 | 15,000 | 7,311 | 189 | 49 | 7,451 | 0.9935 | 0.9753 | 0.9843 | 0.9983 | 0.9977 |
| `snl-pid-r256-f100` | Midjourney | 14,988 | 7,311 | 189 | 105 | 7,383 | 0.9860 | 0.9750 | 0.9805 | 0.9977 | 0.9968 |
| `mns-pid-r128-f100` | Real | 7,500 | 6,891 | 609 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-pid-r128-f100` | SD2.1 | 15,000 | 6,891 | 609 | 990 | 6,510 | 0.8680 | 0.9145 | 0.8906 | 0.9712 | 0.9709 |
| `mns-pid-r128-f100` | SDXL | 15,000 | 6,891 | 609 | 587 | 6,913 | 0.9217 | 0.9190 | 0.9204 | 0.9845 | 0.9849 |
| `mns-pid-r128-f100` | SD3 | 15,000 | 6,891 | 609 | 650 | 6,850 | 0.9133 | 0.9184 | 0.9158 | 0.9807 | 0.9808 |
| `mns-pid-r128-f100` | DALL-E3 | 15,000 | 6,891 | 609 | 231 | 7,269 | 0.9692 | 0.9227 | 0.9454 | 0.9879 | 0.9874 |
| `mns-pid-r128-f100` | Midjourney | 14,988 | 6,891 | 609 | 293 | 7,195 | 0.9609 | 0.9220 | 0.9410 | 0.9892 | 0.9887 |
| `mns-pid-r192-f100` | Real | 7,500 | 7,231 | 269 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-pid-r192-f100` | SD2.1 | 15,000 | 7,231 | 269 | 833 | 6,667 | 0.8889 | 0.9612 | 0.9237 | 0.9842 | 0.9809 |
| `mns-pid-r192-f100` | SDXL | 15,000 | 7,231 | 269 | 225 | 7,275 | 0.9700 | 0.9643 | 0.9672 | 0.9958 | 0.9955 |
| `mns-pid-r192-f100` | SD3 | 15,000 | 7,231 | 269 | 328 | 7,172 | 0.9563 | 0.9638 | 0.9600 | 0.9935 | 0.9932 |
| `mns-pid-r192-f100` | DALL-E3 | 15,000 | 7,231 | 269 | 324 | 7,176 | 0.9568 | 0.9639 | 0.9603 | 0.9933 | 0.9929 |
| `mns-pid-r192-f100` | Midjourney | 14,988 | 7,231 | 269 | 285 | 7,203 | 0.9619 | 0.9640 | 0.9630 | 0.9942 | 0.9936 |
| `mns-pid-r224-f100` | Real | 7,500 | 7,378 | 122 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-pid-r224-f100` | SD2.1 | 15,000 | 7,378 | 122 | 529 | 6,971 | 0.9295 | 0.9828 | 0.9554 | 0.9958 | 0.9958 |
| `mns-pid-r224-f100` | SDXL | 15,000 | 7,378 | 122 | 542 | 6,958 | 0.9277 | 0.9828 | 0.9545 | 0.9954 | 0.9955 |
| `mns-pid-r224-f100` | SD3 | 15,000 | 7,378 | 122 | 809 | 6,691 | 0.8921 | 0.9821 | 0.9350 | 0.9925 | 0.9927 |
| `mns-pid-r224-f100` | DALL-E3 | 15,000 | 7,378 | 122 | 326 | 7,174 | 0.9565 | 0.9833 | 0.9697 | 0.9966 | 0.9966 |
| `mns-pid-r224-f100` | Midjourney | 14,988 | 7,378 | 122 | 364 | 7,124 | 0.9514 | 0.9832 | 0.9670 | 0.9967 | 0.9967 |
| `mns-pid-r256-f10` | Real | 7,500 | 3,059 | 4,441 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-pid-r256-f10` | SD2.1 | 15,000 | 3,059 | 4,441 | 2,278 | 5,222 | 0.6963 | 0.5404 | 0.6085 | 0.5502 | 0.5088 |
| `mns-pid-r256-f10` | SDXL | 15,000 | 3,059 | 4,441 | 2,775 | 4,725 | 0.6300 | 0.5155 | 0.5670 | 0.5048 | 0.4861 |
| `mns-pid-r256-f10` | SD3 | 15,000 | 3,059 | 4,441 | 1,778 | 5,722 | 0.7629 | 0.5630 | 0.6479 | 0.6568 | 0.6406 |
| `mns-pid-r256-f10` | DALL-E3 | 15,000 | 3,059 | 4,441 | 2,798 | 4,702 | 0.6269 | 0.5143 | 0.5650 | 0.5114 | 0.4930 |
| `mns-pid-r256-f10` | Midjourney | 14,988 | 3,059 | 4,441 | 3,876 | 3,612 | 0.4824 | 0.4485 | 0.4648 | 0.4378 | 0.4637 |
| `mns-pid-r256-f25` | Real | 7,500 | 6,917 | 583 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-pid-r256-f25` | SD2.1 | 15,000 | 6,917 | 583 | 656 | 6,844 | 0.9125 | 0.9215 | 0.9170 | 0.9743 | 0.9717 |
| `mns-pid-r256-f25` | SDXL | 15,000 | 6,917 | 583 | 266 | 7,234 | 0.9645 | 0.9254 | 0.9446 | 0.9877 | 0.9875 |
| `mns-pid-r256-f25` | SD3 | 15,000 | 6,917 | 583 | 569 | 6,931 | 0.9241 | 0.9224 | 0.9233 | 0.9775 | 0.9770 |
| `mns-pid-r256-f25` | DALL-E3 | 15,000 | 6,917 | 583 | 742 | 6,758 | 0.9011 | 0.9206 | 0.9107 | 0.9700 | 0.9659 |
| `mns-pid-r256-f25` | Midjourney | 14,988 | 6,917 | 583 | 354 | 7,134 | 0.9527 | 0.9245 | 0.9384 | 0.9867 | 0.9870 |
| `mns-pid-r256-f50` | Real | 7,500 | 7,038 | 462 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |
| `mns-pid-r256-f50` | SD2.1 | 15,000 | 7,038 | 462 | 224 | 7,276 | 0.9701 | 0.9403 | 0.9550 | 0.9934 | 0.9928 |
| `mns-pid-r256-f50` | SDXL | 15,000 | 7,038 | 462 | 164 | 7,336 | 0.9781 | 0.9408 | 0.9591 | 0.9947 | 0.9941 |
| `mns-pid-r256-f50` | SD3 | 15,000 | 7,038 | 462 | 161 | 7,339 | 0.9785 | 0.9408 | 0.9593 | 0.9923 | 0.9913 |
| `mns-pid-r256-f50` | DALL-E3 | 15,000 | 7,038 | 462 | 123 | 7,377 | 0.9836 | 0.9411 | 0.9619 | 0.9939 | 0.9934 |
| `mns-pid-r256-f50` | Midjourney | 14,988 | 7,038 | 462 | 127 | 7,361 | 0.9830 | 0.9409 | 0.9615 | 0.9952 | 0.9944 |

Real-image rows (`Real` subgroup) report TN/FP and specificity; `AI (all)` rows report FN/TP and recall. Train-split generator tables are stored in `generator_metrics.csv` and `per_experiment/*/per_generator_metrics_{train,test}.csv`.

## 3. Train − Validation − Test differences

| Model | tr−val ROC | tr−test ROC | val−test ROC | tr−val Acc | tr−test Acc | tr−val BalAcc | tr−test BalAcc | tr−val F1 | tr−test F1 | val−test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mns-rgb-r256-f100` | +0.0303 | +0.1107 | +0.0804 | +0.0253 | +0.1770 | +0.0386 | +0.1064 | +0.0162 | +0.1328 | +0.1166 |
| `mns-pid-r256-f100` | +0.0017 | +0.0022 | +0.0005 | +0.0060 | +0.0104 | +0.0074 | +0.0122 | +0.0036 | +0.0063 | +0.0027 |
| `mnl-pid-r256-f100` | +0.0009 | +0.0005 | -0.0004 | +0.0019 | +0.0076 | +0.0022 | +0.0053 | +0.0011 | +0.0046 | +0.0035 |
| `sns-pid-r256-f100` | +0.0015 | +0.0049 | +0.0035 | +0.0071 | +0.0198 | +0.0138 | +0.0249 | +0.0043 | +0.0120 | +0.0077 |
| `snl-pid-r256-f100` | +0.0008 | +0.0025 | +0.0017 | +0.0045 | +0.0140 | +0.0092 | +0.0156 | +0.0027 | +0.0085 | +0.0058 |
| `mns-pid-r128-f100` | +0.0065 | +0.0159 | +0.0094 | +0.0142 | +0.0499 | +0.0242 | +0.0557 | +0.0086 | +0.0311 | +0.0225 |
| `mns-pid-r192-f100` | +0.0030 | +0.0066 | +0.0035 | +0.0106 | +0.0270 | +0.0127 | +0.0265 | +0.0065 | +0.0168 | +0.0102 |
| `mns-pid-r224-f100` | +0.0020 | +0.0043 | +0.0023 | +0.0087 | +0.0361 | +0.0107 | +0.0278 | +0.0053 | +0.0227 | +0.0174 |
| `mns-pid-r256-f10` | +0.0049 | +0.0133 | +0.0083 | -0.0074 | +0.1046 | +0.0031 | +0.0083 | -0.0061 | +0.0901 | +0.0962 |
| `mns-pid-r256-f25` | +0.0032 | +0.0121 | +0.0088 | +0.0092 | +0.0340 | +0.0081 | +0.0288 | +0.0057 | +0.0213 | +0.0157 |
| `mns-pid-r256-f50` | +0.0012 | +0.0042 | +0.0029 | +0.0043 | +0.0148 | +0.0111 | +0.0223 | +0.0026 | +0.0089 | +0.0063 |

**Unusual differences (highlighted):**
- `mns-rgb-r256-f100` (RGB-only): train−test ROC-AUC −0.111 and train−test F1 −0.133 — by far the largest drop; its test recall collapses (0.895 → 0.682). This is the only model with a material gap.
- Several RGB+PiD models score *higher on test than on validation* (val−test ROC-AUC > 0.0004 for `mnl`, `sns`, `snl`, `mns-pid-r224`, `mns-pid-f50`) — small in magnitude but directionally unusual; consistent with test being slightly easier than validation for these near-saturated models, and relevant to the shared-family question (930 test rows sit in families also present in train).
- `mns-pid-r256-f10` is near chance on all three splits (0.53–0.55 ROC-AUC) — under-fit, as expected at 10% training data.
- Small gaps are **not** treated as proof of generalization: shared source families (31 families, 240 train / 930 test rows) and the near-saturated score distributions mean gap size alone is weak evidence here.

## 4. Independent recomputation (section 1.6) — results

All stored metrics were recomputed from the saved prediction Parquets using independent formulas.

| Check | Result |
|---|---|
| positive_class_is_ai_label_1 | `True` |
| label_generator_mapping_consistent | `True` |
| threshold_application_exact | `True` |
| confusion_matrices_match_exactly | `True` |
| ap_and_trapezoid_labelled_correctly | `True` |
| train_and_test_prediction_files_distinct | `True` |
| no_train_test_prediction_reuse | `True` |
| threshold_partitions | `['threshold_sel_2698']` |

Maximum absolute differences (stored vs recomputed, over all 11 models × 3 splits):

| Metric | max abs diff |
|---|---:|
| accuracy | 0.00e+00 |
| average_precision | 0.00e+00 |
| balanced_accuracy | 0.00e+00 |
| brier_score | 0.00e+00 |
| ece_10bin | 0.00e+00 |
| f1_score | 2.22e-16 |
| fnr | 0.00e+00 |
| fpr_at_threshold | 0.00e+00 |
| pr_auc_trapezoidal | 0.00e+00 |
| precision | 0.00e+00 |
| recall | 0.00e+00 |
| roc_auc | 0.00e+00 |
| tpr_at_10pct_fpr | 0.00e+00 |
| tpr_at_1pct_fpr | 0.00e+00 |
| tpr_at_5pct_fpr | 0.00e+00 |
| confusion matrices exact (integer equality) | True |

**Interpretation:** no numerical discrepancy was found. Positive class is `label_a`=1 (AI), verified by label↔generator mapping and score orientation on every split. The stored `pr_auc` is Average Precision; `pr_auc_trapezoidal` is the trapezoidal PR area; both recomputed values match their stored counterparts and are generally different numbers (e.g. test AP vs trapz shown in section 1.2), so the two definitions are not conflated. Threshold application is exactly `score >= threshold` on every stored row.

## 5. Inconsistencies, gaps and missing metrics

- **No numerical inconsistencies found** between stored and independently recomputed metrics (max abs diff ≤ 1e-12; confusion matrices exactly equal).
- Validation metrics for `tpr_at_10pct_fpr`, `pr_auc_trapezoidal`, `brier_score`, `ece_10bin` and `specificity` were not stored during training; this audit computed them from the stored `validation_predictions.parquet` (values marked audit-computed in `phase1_all_metrics.csv`). They are not missing from the final tables.
- Generator-wise tables exist for train and test; generator-wise validation metrics were never produced in training or evaluation — `N/A` (not requested in the original protocol; available on request from stored validation predictions).
- Bootstrap CIs exist for train/test only (evaluation phase); validation CIs `N/A`.
- Efficiency (params/MACs/FLOPs/latency) is model-level, measured once per checkpoint during evaluation; not split-specific.
- Trapezoidal PR-AUC is mathematically close to AP on these near-saturated score distributions (both listed in section 1.2 to keep the definitions explicit).

## 6. Artifact inventory (as read)

- `train_results.csv` (11 rows), `test_results.csv` (11 rows), `train_vs_validation_vs_test.csv`, `generator_metrics.csv` (154 rows).
- 11 × `per_experiment/*/metrics.json` + `report.md` + `per_generator_metrics_{train,test}.csv` + curve CSVs + plots.
- `evaluation_summary.json`, `prediction_integrity.json`, `integrity_context.json`, `integrity_report.md`, `verification.json`, `progress.json`, `evaluation.log`.
- 22 evaluation prediction Parquets + 11 training-time validation prediction Parquets.

Machine-readable companion files: `phase1_all_metrics.csv` (every model/split/metric with stored value, recomputed value, absolute difference and provenance) and `phase1_recompute_checks.json`.
