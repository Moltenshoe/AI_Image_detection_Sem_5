# Phase 7 - Final Test Evaluation of the 75 Forensic Experiments

**Status:** COMPLETE - 75/75 experiments evaluated on the untouched Defactify test split.

**Scope:** final comparative evaluation only. No training, retraining, model selection, threshold tuning, PCA/scaler fitting, or feature selection was performed on test. Test labels were used only after predictions were frozen, for metric computation.

**Phase 6 source:** `outputs/forensic_matrix_phase6_v1/`  
**Phase 7 output:** `outputs/phase7_test_evaluation_v1/`  
**Audit:** `audit_report.md` - PASS  
**Verification:** `verification.json` - PASS, issues = []

## 1. Execution summary

| Item | Result |
|---|---:|
| Experiments requested | 75 |
| Completed | **75** |
| Failed | **0** |
| Skipped / not started | **0** |
| Total wall time | **1,312.04 s (21 min 52 s)** |
| One-time 45k feature extraction | 1,260.23 s |
| 74 cached-feature evaluations | 39.31 s total (mean 0.53 s) |
| Peak process RSS | **2.11 GB** |
| Minimum available RAM | **7.74 GB** |
| Minimum free disk | **24.13 GB** |
| CPU / GPU | 4 CPU threads; GPU idle (~80 MiB, monitoring only) |
| Test prediction rows | **3,375,000** (75 x 45,000) |

All 75 runs are sequential. No memory, disk, or MemoryGuard stop condition was reached. No experiment was retried.

## 2. Test population

| Subgroup | Count |
|---|---:|
| Total test images | 45,000 |
| Real (label 0) | 7,500 |
| AI (label 1) | 37,500 |
| SD2.1 | 7,500 |
| SDXL | 7,500 |
| SD3 | 7,500 |
| DALL-E3 | 7,500 |
| Midjourney | 7,500 |

The test split is the full raw Defactify test partition (8 Parquet shards, 5,625 rows each). The standardized prediction schema is preserved: `sample_idx, image_id, split, label_a, label_b, generator_name, raw_score`; AI = 1 and higher scores mean stronger AI evidence.

## 3. Methodology

1. Loaded each Phase 6 `best_checkpoint.pt`, its `config.json`, ordered feature names, and any train-fitted PCA artifact.
2. Extracted the 111 forensic features for the 45,000 test images once into an isolated Phase 7 cache. The cache schema fingerprint matches the current feature contract (`38bd7a0a10a8ddc9`).
3. Applied train-fitted PCA/scaler objects only as transforms; no test fitting. The 18 PCA fits are all provenance-verified as `fit_split=train`, 42,000 samples.
4. Read each frozen threshold from `validation_results.json`; its partition is `threshold_sel_2700` and its sample IDs exactly equal the canonical fusion threshold-selection set. The threshold was reproduced for all 75 (max abs difference < 1e-12).
5. Scored all test images with `raw_score >= frozen_threshold` as the binary rule.
6. Computed global, class-subset, and per-generator metrics after scores were written. No label was used in model input or threshold selection.

## 4. Headline test results

Across the 75 configurations (test split):

| Metric | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| ROC-AUC | **0.8488** | 0.8824 | 0.5848 | **0.9616** |
| PR-AUC | **0.9579** | 0.9699 | 0.8548 | **0.9919** |
| Balanced accuracy | 0.7737 | 0.7912 | 0.5671 | 0.8977 |
| Accuracy | 0.7693 | - | - | - |
| Precision | 0.9456 | - | - | - |
| Recall | 0.7671 | - | - | - |
| Specificity | 0.7803 | - | - | - |
| F1 | 0.8420 | - | - | - |

The class balance is 5:1 AI:real, so accuracy is inflated relative to balanced accuracy; balanced accuracy is the more informative thresholded summary. PR-AUC has a high no-skill baseline (0.833) in this population.

### Test ROC-AUC top 20

| Test rank | Experiment | Model | Representation | ROC-AUC | PR-AUC | Balanced acc. | Accuracy | Recall | Specificity |
|---|---|---|---|---|---|---|---|---|---|
| 1 | forensic_mlp_small_b111_r256_f100 | tiny_mlp | Full111 | 0.9616 | 0.9917 | 0.8977 | 0.8731 | 0.8608 | 0.9347 |
| 2 | forensic_mlp_large_b111_r256_f100 | tiny_mlp | Full111 | 0.9609 | 0.9919 | 0.8902 | 0.8488 | 0.8281 | 0.9524 |
| 3 | forensic_xgb_default_b111_pca83_r256_f100 | xgboost | Full111 / PCA83 | 0.9496 | 0.9886 | 0.8737 | 0.8481 | 0.8353 | 0.9121 |
| 4 | forensic_xgb_default_b111_r256_f50 | xgboost | Full111 | 0.9458 | 0.9878 | 0.8720 | 0.8697 | 0.8685 | 0.8756 |
| 5 | forensic_xgb_default_b111_r256_f75 | xgboost | Full111 | 0.9449 | 0.9878 | 0.8574 | 0.8015 | 0.7735 | 0.9412 |
| 6 | forensic_xgb_default_branch_ABE_pca67_f100 | xgboost | Branches_ABE / PCA67 | 0.9447 | 0.9870 | 0.8665 | 0.8961 | 0.9110 | 0.8220 |
| 7 | forensic_xgb_default_b111_pca55_r256_f100 | xgboost | Full111 / PCA55 | 0.9429 | 0.9870 | 0.8664 | 0.8599 | 0.8567 | 0.8761 |
| 8 | forensic_xgb_default_branch_ABCD_pca63_f100 | xgboost | Branches_ABC_LBPD_MFR / PCA63 | 0.9427 | 0.9872 | 0.8650 | 0.8709 | 0.8738 | 0.8561 |
| 9 | forensic_xgb_default_b111_r256_f100 | xgboost | Full111 | 0.9422 | 0.9873 | 0.8689 | 0.8492 | 0.8394 | 0.8984 |
| 10 | forensic_catboost_default_b111_r256_f100 | catboost | Full111 | 0.9409 | 0.9867 | 0.8691 | 0.8553 | 0.8484 | 0.8899 |
| 11 | forensic_xgb_default_branch_ABE_f100 | xgboost | Branches_ABE | 0.9398 | 0.9865 | 0.8547 | 0.8144 | 0.7942 | 0.9152 |
| 12 | forensic_catboost_default_b111_r256_f50 | catboost | Full111 | 0.9398 | 0.9862 | 0.8654 | 0.8685 | 0.8701 | 0.8608 |
| 13 | forensic_catboost_default_b111_r256_f75 | catboost | Full111 | 0.9397 | 0.9864 | 0.8680 | 0.8604 | 0.8566 | 0.8795 |
| 14 | forensic_xgb_default_b64_r256_f100 | xgboost | Budget64 | 0.9393 | 0.9865 | 0.8538 | 0.8078 | 0.7848 | 0.9228 |
| 15 | forensic_catboost_default_b64_r256_f100 | catboost | Budget64 | 0.9372 | 0.9857 | 0.8631 | 0.8620 | 0.8614 | 0.8648 |
| 16 | forensic_xgb_default_branch_AB_pca48_f100 | xgboost | Branches_AB / PCA48 | 0.9371 | 0.9857 | 0.8559 | 0.8412 | 0.8339 | 0.8779 |
| 17 | forensic_xgb_default_branch_ABCD_f100 | xgboost | Branches_ABC_LBPD_MFR | 0.9363 | 0.9855 | 0.8477 | 0.7954 | 0.7693 | 0.9260 |
| 18 | forensic_xgb_default_branch_ABCD_pca42_f100 | xgboost | Branches_ABC_LBPD_MFR / PCA42 | 0.9359 | 0.9855 | 0.8577 | 0.8607 | 0.8622 | 0.8533 |
| 19 | forensic_xgb_default_branch_ABE_pca45_f100 | xgboost | Branches_ABE / PCA45 | 0.9357 | 0.9845 | 0.8591 | 0.8886 | 0.9034 | 0.8148 |
| 20 | forensic_xgb_default_branch_AB_pca32_f100 | xgboost | Branches_AB / PCA32 | 0.9356 | 0.9854 | 0.8522 | 0.8342 | 0.8251 | 0.8793 |

### Top 5 by test PR-AUC

| Experiment | Model | ROC-AUC | PR-AUC |
|---|---|---|---|
| forensic_mlp_large_b111_r256_f100 | tiny_mlp | 0.9609 | 0.9919 |
| forensic_mlp_small_b111_r256_f100 | tiny_mlp | 0.9616 | 0.9917 |
| forensic_xgb_default_b111_pca83_r256_f100 | xgboost | 0.9496 | 0.9886 |
| forensic_xgb_default_b111_r256_f50 | xgboost | 0.9458 | 0.9878 |
| forensic_xgb_default_b111_r256_f75 | xgboost | 0.9449 | 0.9878 |

### Test bottom 5

| Test rank | Experiment | Model | ROC-AUC | PR-AUC | Balanced acc. | Accuracy | Recall | Specificity |
|---|---|---|---|---|---|---|---|---|
| 71 | forensic_xgb_default_branch_D_MFR_pca2_f100 | xgboost | 0.5996 | 0.8715 | 0.5723 | 0.6659 | 0.7127 | 0.4319 |
| 72 | forensic_xgb_default_branch_D_MFR_pca3_f100 | xgboost | 0.5988 | 0.8684 | 0.5742 | 0.6298 | 0.6576 | 0.4908 |
| 73 | forensic_logreg_default_branch_D_MFR_f100 | logistic_regression | 0.5923 | 0.8614 | 0.5671 | 0.7563 | 0.8509 | 0.2833 |
| 74 | forensic_logreg_default_branch_D_MFR_pca2_f100 | logistic_regression | 0.5910 | 0.8624 | 0.5698 | 0.6617 | 0.7076 | 0.4320 |
| 75 | forensic_logreg_default_branch_D_MFR_pca3_f100 | logistic_regression | 0.5848 | 0.8548 | 0.5682 | 0.7291 | 0.8096 | 0.3268 |

## 5. Best validation performers vs test

Ranking below uses the Phase 6 canonical validation metric (`threshold_sel_2700` ROC-AUC), not test. Test results are shown only for comparison.

| Experiment | Model | Val ROC-AUC | Val PR-AUC | Test ROC-AUC | Test PR-AUC | Delta ROC-AUC |
|---|---|---|---|---|---|---|
| forensic_mlp_large_b111_r256_f100 | tiny_mlp | 0.9940 | 0.9988 | 0.9609 | 0.9919 | -0.0331 |
| forensic_mlp_small_b111_r256_f100 | tiny_mlp | 0.9910 | 0.9981 | 0.9616 | 0.9917 | -0.0294 |
| forensic_xgb_default_b111_r256_f75 | xgboost | 0.9705 | 0.9936 | 0.9449 | 0.9878 | -0.0256 |
| forensic_xgb_default_b111_r256_f100 | xgboost | 0.9698 | 0.9934 | 0.9422 | 0.9873 | -0.0276 |
| forensic_xgb_default_b111_pca83_r256_f100 | xgboost | 0.9672 | 0.9928 | 0.9496 | 0.9886 | -0.0176 |
| forensic_xgb_default_b111_r256_f50 | xgboost | 0.9670 | 0.9929 | 0.9458 | 0.9878 | -0.0212 |
| forensic_catboost_default_b111_r256_f100 | catboost | 0.9668 | 0.9927 | 0.9409 | 0.9867 | -0.0259 |
| forensic_xgb_default_b64_r256_f100 | xgboost | 0.9656 | 0.9926 | 0.9393 | 0.9865 | -0.0263 |
| forensic_xgb_default_b111_pca55_r256_f100 | xgboost | 0.9654 | 0.9925 | 0.9429 | 0.9870 | -0.0225 |
| forensic_catboost_default_b111_r256_f75 | catboost | 0.9651 | 0.9924 | 0.9397 | 0.9864 | -0.0255 |

The two TinyMLP models were strongest in validation and remained strongest on test, but both lost about 0.03 ROC-AUC. The validation-to-test rank correlation is high (Spearman **0.981** for `threshold_sel` AUC and **0.981** for full-validation AUC), so validation ranking is broadly preserved even though absolute scores fall.

## 6. Model-family comparison

| Model family | N | Mean ROC-AUC | Mean PR-AUC | Mean bal. acc. | Mean accuracy | Mean recall | Mean specificity | Best ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| tiny_mlp | 2 | 0.9612 | 0.9918 | 0.8940 | 0.8609 | 0.8444 | 0.9435 | 0.9616 |
| catboost | 7 | 0.8958 | 0.9735 | 0.8180 | 0.8068 | 0.8011 | 0.8349 | 0.9409 |
| xgboost | 33 | 0.8665 | 0.9643 | 0.7893 | 0.7736 | 0.7658 | 0.8128 | 0.9496 |
| logistic_regression | 33 | 0.8143 | 0.9461 | 0.7415 | 0.7515 | 0.7565 | 0.7264 | 0.9283 |

**Important:** these means are over each family Phase 6 matrix composition, not a matched factorial comparison. XGBoost and LogReg each include 16 branch and 18 PCA variants, while CatBoost has only budget/fraction runs. On the matched full-feature 111 (b111) configurations, test ROC-AUC is: MLP-small 0.9616, MLP-large 0.9609, XGBoost 0.9422, CatBoost 0.9409, LogReg 0.9283.

## 7. Phase 6 groups

| Phase 6 group | N | Mean ROC-AUC | Mean PR-AUC | Mean bal. acc. | Mean accuracy | Best ROC-AUC |
|---|---|---|---|---|---|---|
| forensic_models | 2 | 0.9612 | 0.9918 | 0.8940 | 0.8609 | 0.9616 |
| forensic_fractions | 6 | 0.9377 | 0.9856 | 0.8611 | 0.8544 | 0.9458 |
| forensic_budgets | 15 | 0.8657 | 0.9642 | 0.7821 | 0.7715 | 0.9422 |
| forensic_pca | 36 | 0.8304 | 0.9519 | 0.7574 | 0.7581 | 0.9496 |
| forensic_branches | 16 | 0.8269 | 0.9510 | 0.7547 | 0.7491 | 0.9398 |

## 8. Feature representations, branches, and PCA

| Representation | N | Mean ROC-AUC | Mean PR-AUC | Mean bal. acc. | Mean acc. | Min AUC | Max AUC |
|---|---|---|---|---|---|---|---|
| Full111 | 11 | 0.9417 | 0.9867 | 0.8677 | 0.8557 | 0.9267 | 0.9616 |
| Budget64 | 3 | 0.9273 | 0.9832 | 0.8438 | 0.8408 | 0.9054 | 0.9393 |
| Full111 / PCA83 | 2 | 0.9240 | 0.9812 | 0.8472 | 0.8460 | 0.8983 | 0.9496 |
| Branches_ABE | 2 | 0.9204 | 0.9794 | 0.8430 | 0.8376 | 0.9009 | 0.9398 |
| Branches_ABE / PCA67 | 2 | 0.9167 | 0.9775 | 0.8410 | 0.8755 | 0.8886 | 0.9447 |
| Branches_ABC_LBPD_MFR / PCA63 | 2 | 0.9145 | 0.9799 | 0.8281 | 0.8569 | 0.8864 | 0.9427 |
| Branches_AB | 2 | 0.9128 | 0.9791 | 0.8319 | 0.8207 | 0.8923 | 0.9334 |
| Full111 / PCA55 | 2 | 0.9127 | 0.9785 | 0.8317 | 0.8453 | 0.8824 | 0.9429 |
| Branches_AB / PCA48 | 2 | 0.9116 | 0.9786 | 0.8285 | 0.8342 | 0.8861 | 0.9371 |
| Branches_ABC_LBPD_MFR | 2 | 0.9107 | 0.9788 | 0.8225 | 0.8122 | 0.8850 | 0.9363 |
| Branches_AB / PCA32 | 2 | 0.9081 | 0.9777 | 0.8208 | 0.7884 | 0.8807 | 0.9356 |
| Branches_ABC_LBPD_MFR / PCA42 | 2 | 0.9062 | 0.9775 | 0.8208 | 0.8453 | 0.8766 | 0.9359 |
| Branches_ABE / PCA45 | 2 | 0.9049 | 0.9743 | 0.8231 | 0.8729 | 0.8740 | 0.9357 |
| Budget32 | 3 | 0.8951 | 0.9740 | 0.8130 | 0.8157 | 0.8571 | 0.9163 |
| Branches_A / PCA25 | 2 | 0.8890 | 0.9729 | 0.7979 | 0.8031 | 0.8624 | 0.9155 |
| Branches_A / PCA17 | 2 | 0.8871 | 0.9719 | 0.7990 | 0.7710 | 0.8620 | 0.9123 |
| Branches_A | 2 | 0.8858 | 0.9721 | 0.7981 | 0.8048 | 0.8651 | 0.9066 |
| Budget16 | 3 | 0.8440 | 0.9589 | 0.7377 | 0.6612 | 0.8110 | 0.8606 |
| Branches_E | 2 | 0.8130 | 0.9416 | 0.7493 | 0.7740 | 0.7712 | 0.8549 |
| Branches_E / PCA19 | 2 | 0.8079 | 0.9397 | 0.7420 | 0.7806 | 0.7531 | 0.8628 |
| Branches_C_LBP / PCA12 | 2 | 0.8050 | 0.9480 | 0.7320 | 0.6813 | 0.7680 | 0.8420 |
| Branches_C_LBP | 2 | 0.7996 | 0.9467 | 0.7239 | 0.6610 | 0.7674 | 0.8317 |
| Branches_E / PCA13 | 2 | 0.7839 | 0.9333 | 0.7174 | 0.7360 | 0.7373 | 0.8305 |
| Branches_B | 2 | 0.7711 | 0.9414 | 0.6940 | 0.6374 | 0.7314 | 0.8108 |
| Branches_B / PCA22 | 2 | 0.7655 | 0.9398 | 0.6931 | 0.6005 | 0.7263 | 0.8047 |
| Branches_C_LBP / PCA8 | 2 | 0.7620 | 0.9359 | 0.6812 | 0.5681 | 0.7179 | 0.8062 |
| Branches_B / PCA15 | 2 | 0.7604 | 0.9385 | 0.6873 | 0.5966 | 0.7270 | 0.7938 |
| Budget8 | 3 | 0.7254 | 0.9196 | 0.6526 | 0.6852 | 0.7071 | 0.7404 |
| Branches_D_MFR | 2 | 0.6020 | 0.8685 | 0.5750 | 0.6450 | 0.5923 | 0.6116 |
| Branches_D_MFR / PCA2 | 2 | 0.5953 | 0.8670 | 0.5710 | 0.6638 | 0.5910 | 0.5996 |
| Branches_D_MFR / PCA3 | 2 | 0.5918 | 0.8616 | 0.5712 | 0.6795 | 0.5848 | 0.5988 |

The full 111-feature representation is strongest on average. PCA83 is effectively lossless for XGBoost on test (0.9496 vs 0.9422 for plain b111), and branch subsets AB/ABE/ABCD remain competitive. The D_MFR branch is near chance (0.59-0.61 AUC), consistent with its weak validation signal and with multiple-JPEG-residual features carrying little independent class information.

## 9. Per-generator performance

Each generator row compares that generator 7,500 images against the 7,500 real test images. FPR is shared across generators within an experiment because the same real set and threshold are used.

| Generator | N | Mean ROC-AUC vs Real | Min | Max | Mean PR-AUC | Mean recall | Mean FPR | Worst-in-run count |
|---|---|---|---|---|---|---|---|---|
| DALL-E3 | 75 | 0.8122 | 0.5097 | 0.9512 | 0.7864 | 0.6977 | 0.2197 | 38 |
| Midjourney | 75 | 0.8760 | 0.6975 | 0.9640 | 0.8636 | 0.8066 | 0.2197 | 3 |
| SD2.1 | 75 | 0.8053 | 0.4984 | 0.9642 | 0.7847 | 0.6709 | 0.2197 | 25 |
| SD3 | 75 | 0.8533 | 0.4769 | 0.9826 | 0.8477 | 0.7922 | 0.2197 | 9 |
| SDXL | 75 | 0.8969 | 0.6301 | 0.9932 | 0.8849 | 0.8681 | 0.2197 | 0 |

**Findings:** SDXL is consistently the easiest generator (mean AUC 0.8969); DALL-E3 (0.8122) and SD2.1 (0.8053) are hardest. DALL-E3 is the worst generator for 38/75 experiments and SD2.1 for 25/75. The mean within-experiment generator AUC spread is **0.146**, so aggregate AUC hides substantial generator-specific dependence.

## 10. Validation-to-test generalization

### Aggregate gaps (test minus validation, full 9,000-row validation)

| Metric (test minus validation) | Mean Delta | Median Delta | Min Delta | Max Delta | Mean abs Delta |
|---|---|---|---|---|---|
| ROC-AUC | -0.0272 | -0.0275 | -0.0929 | 0.0006 | 0.0272 |
| PR-AUC | -0.0079 | -0.0067 | -0.0414 | 0.0025 | 0.0083 |
| Balanced accuracy | -0.0336 | -0.0366 | -0.0731 | 0.0033 | 0.0337 |
| Accuracy | -0.0491 | -0.0450 | -0.1430 | 0.0385 | 0.0511 |
| Precision | -0.0051 | -0.0045 | -0.0387 | 0.0081 | 0.0078 |
| Recall | -0.0568 | -0.0515 | -0.1879 | 0.0672 | 0.0623 |
| F1 | -0.0383 | -0.0315 | -0.1493 | 0.0377 | 0.0405 |

- Mean ROC-AUC drop: **0.0272** (median 0.0275).
- Mean PR-AUC drop: **0.0079**; PR is buffered by the high 5:1 prevalence and high baseline.
- Mean balanced-accuracy drop: **0.0336**.
- **30/75** experiments lost at least 0.03 ROC-AUC; **3/75** lost at least 0.05; only **1/75** improved (by 0.0006).
- **51/75** meet the broader substantial flag (AUC drop >= 0.03 or BA drop >= 0.03).
- Threshold portability is reasonable: mean validation FPR 0.209 versus test FPR 0.220, while mean recall falls 0.824 to 0.767. The dominant issue is harder positives, not a wholesale threshold shift.

### Largest AUC degradations

| Experiment | Model | Val ROC-AUC | Test ROC-AUC | AUC drop | Val bal. acc. | Test bal. acc. | BA drop |
|---|---|---|---|---|---|---|---|
| forensic_xgb_default_branch_D_MFR_f100 | xgboost | 0.7045 | 0.6116 | 0.0929 | 0.6524 | 0.5829 | 0.0695 |
| forensic_xgb_default_branch_D_MFR_pca3_f100 | xgboost | 0.6780 | 0.5988 | 0.0792 | 0.6331 | 0.5742 | 0.0589 |
| forensic_xgb_default_branch_B_pca15_f100 | xgboost | 0.8481 | 0.7938 | 0.0543 | 0.7674 | 0.7190 | 0.0484 |
| forensic_logreg_default_branch_E_f100 | logistic_regression | 0.8198 | 0.7712 | 0.0486 | 0.7507 | 0.7234 | 0.0272 |
| forensic_logreg_default_branch_E_pca19_f100 | logistic_regression | 0.8014 | 0.7531 | 0.0484 | 0.7315 | 0.7044 | 0.0271 |
| forensic_logreg_default_branch_E_pca13_f100 | logistic_regression | 0.7850 | 0.7373 | 0.0477 | 0.7192 | 0.6855 | 0.0337 |
| forensic_xgb_default_branch_B_pca22_f100 | xgboost | 0.8521 | 0.8047 | 0.0473 | 0.7753 | 0.7335 | 0.0417 |
| forensic_xgb_default_branch_E_f100 | xgboost | 0.9022 | 0.8549 | 0.0473 | 0.8273 | 0.7753 | 0.0521 |
| forensic_xgb_default_b8_r256_f100 | xgboost | 0.7754 | 0.7288 | 0.0466 | 0.6817 | 0.6510 | 0.0307 |
| forensic_xgb_default_branch_B_f100 | xgboost | 0.8570 | 0.8108 | 0.0462 | 0.7719 | 0.7304 | 0.0415 |

The largest relative degradation is concentrated in weak branch-only models (D_MFR, B, E), which were already low in validation. The strongest models degrade by about 0.03, not catastrophically.

## 11. Dataset shortcuts and generator-specific dependence

- **Duplicate exposure is tiny.** 9/45,000 test rows (0.020%) are exact pixel duplicates of train/validation images; 10 rows (0.022%) share a 256-bit dHash. One near-duplicate test-train pair was previously identified. No test sample was removed or reordered. This cannot explain the observed AUC levels, but it is a small optimistic bias.
- **Within-test near-duplicates exist** (6,410 pairs at Hamming 1-4), so effective diversity of the 45,000 test images is slightly below nominal. The population was retained as required.
- **Generator dependence is strong.** Per-generator mean AUC ranges from 0.805 (SD2.1) to 0.897 (SDXL), and the average within-experiment spread is 0.146. DALL-E3 and SD2.1 are systematically harder.
- **Feature dependence is structural.** D_MFR-only models are near chance while full-111 models reach 0.94-0.96. This is expected for handcrafted forensic statistics but means scores partly reflect which generator-specific traces are present, not a single universal AI signature.
- **No test-label leakage was found.** Labels are attached only after scoring; the threshold is frozen from validation; no transformation is fit on test; the model never receives labels.

**Interpretation:** the results show genuine above-chance generalization, but they should not be read as evidence of a generator-agnostic detector. High aggregate AUC is partly attributable to stable generator fingerprints in the Defactify test set. A true shortcut claim (for example caption or file-format leakage) is not supported by this audit; the main observed dependence is on generator family.

## 12. Artifact verification

| Check | Result |
|---|---|
| Experiment count | 75/75 |
| Prediction files | 75/75 |
| Prediction rows | 3,375,000 (= 75 x 45,000) |
| Row schema and order | PASS |
| Unique sample IDs / image IDs per file | PASS |
| Labels (7,500 real / 37,500 AI) | PASS in every file |
| Non-finite scores | none |
| Metrics recomputed from saved predictions | exact match, 0 discrepancies |
| Confusion matrices | 75/75 |
| Per-experiment metric records | 75/75 |
| Threshold provenance | 75/75 `threshold_sel_2700` |
| Test cache schema fingerprint | matches `38bd7a0a10a8ddc9` |
| Phase 6 artifacts or caches modified | **0** |
| Test split only | PASS |

`verification.json` records `status: PASS` and `issues: []`.

## 13. Limitations

1. Test metrics are a single held-out evaluation; no confidence intervals or repeated splits are available. Small rank differences (especially within the top five) are not statistically resolved.
2. The test set has 5:1 AI:real balance and equal generator counts; aggregate metrics weight generators equally but do not reflect any real-world prevalence.
3. Frozen thresholds were optimized for balanced accuracy on 2,700 validation samples. Test FPR (0.220) is close to validation (0.209), but recall falls, so thresholded metrics are sensitive to the score shift.
4. Per-generator vs-real metrics reuse the same 7,500 real images, so generator comparisons are correlated.
5. Approximately 0.02% of test images overlap train/validation duplicates; within-test near-duplicates reduce effective sample size.
6. Test labels were used once, after prediction freezing. No model selection or hyperparameter decision is based on them.

## 14. Conclusions

1. All 75 Phase 6 forensic experiments were successfully evaluated on the complete 45,000-image test split with frozen validation thresholds.
2. Test performance is strong for the best models but lower than validation: mean ROC-AUC 0.8488, mean PR-AUC 0.9579, mean balanced accuracy 0.7737.
3. The highest test ROC-AUC is **0.9616** (`forensic_mlp_small_b111_r256_f100`), followed by **0.9609** (`forensic_mlp_large_b111_r256_f100`). The highest test PR-AUC is 0.9919 (MLP-large). These are comparative results, **not an unbiased winner selection**.
4. The best validation model (MLP-large, 0.9940 validation AUC) remains second on test (0.9609); validation ranking is highly correlated with test (Spearman 0.981).
5. TinyMLP is the strongest family, XGBoost the strongest tree family, CatBoost intermediate, and LogReg weakest. Full-111 features outperform most branches/PCA variants; D_MFR-only configurations are near chance.
6. Validation-to-test degradation is real but moderate for strong models (~0.03 AUC) and severe for weak branch models (up to 0.093 AUC).
7. No missing or invalid artifacts were found; Phase 6 outputs remained untouched.

## 15. Appendix - complete test ranking

| # | Experiment | Model | Representation | ROC-AUC | PR-AUC | Bal. acc. | Accuracy | Recall | Specificity |
|---|---|---|---|---|---|---|---|---|---|
| 1 | forensic_mlp_small_b111_r256_f100 | tiny_mlp | Full111 | 0.9616 | 0.9917 | 0.8977 | 0.8731 | 0.8608 | 0.9347 |
| 2 | forensic_mlp_large_b111_r256_f100 | tiny_mlp | Full111 | 0.9609 | 0.9919 | 0.8902 | 0.8488 | 0.8281 | 0.9524 |
| 3 | forensic_xgb_default_b111_pca83_r256_f100 | xgboost | Full111 / PCA83 | 0.9496 | 0.9886 | 0.8737 | 0.8481 | 0.8353 | 0.9121 |
| 4 | forensic_xgb_default_b111_r256_f50 | xgboost | Full111 | 0.9458 | 0.9878 | 0.8720 | 0.8697 | 0.8685 | 0.8756 |
| 5 | forensic_xgb_default_b111_r256_f75 | xgboost | Full111 | 0.9449 | 0.9878 | 0.8574 | 0.8015 | 0.7735 | 0.9412 |
| 6 | forensic_xgb_default_branch_ABE_pca67_f100 | xgboost | Branches_ABE / PCA67 | 0.9447 | 0.9870 | 0.8665 | 0.8961 | 0.9110 | 0.8220 |
| 7 | forensic_xgb_default_b111_pca55_r256_f100 | xgboost | Full111 / PCA55 | 0.9429 | 0.9870 | 0.8664 | 0.8599 | 0.8567 | 0.8761 |
| 8 | forensic_xgb_default_branch_ABCD_pca63_f100 | xgboost | Branches_ABC_LBPD_MFR / PCA63 | 0.9427 | 0.9872 | 0.8650 | 0.8709 | 0.8738 | 0.8561 |
| 9 | forensic_xgb_default_b111_r256_f100 | xgboost | Full111 | 0.9422 | 0.9873 | 0.8689 | 0.8492 | 0.8394 | 0.8984 |
| 10 | forensic_catboost_default_b111_r256_f100 | catboost | Full111 | 0.9409 | 0.9867 | 0.8691 | 0.8553 | 0.8484 | 0.8899 |
| 11 | forensic_xgb_default_branch_ABE_f100 | xgboost | Branches_ABE | 0.9398 | 0.9865 | 0.8547 | 0.8144 | 0.7942 | 0.9152 |
| 12 | forensic_catboost_default_b111_r256_f50 | catboost | Full111 | 0.9398 | 0.9862 | 0.8654 | 0.8685 | 0.8701 | 0.8608 |
| 13 | forensic_catboost_default_b111_r256_f75 | catboost | Full111 | 0.9397 | 0.9864 | 0.8680 | 0.8604 | 0.8566 | 0.8795 |
| 14 | forensic_xgb_default_b64_r256_f100 | xgboost | Budget64 | 0.9393 | 0.9865 | 0.8538 | 0.8078 | 0.7848 | 0.9228 |
| 15 | forensic_catboost_default_b64_r256_f100 | catboost | Budget64 | 0.9372 | 0.9857 | 0.8631 | 0.8620 | 0.8614 | 0.8648 |
| 16 | forensic_xgb_default_branch_AB_pca48_f100 | xgboost | Branches_AB / PCA48 | 0.9371 | 0.9857 | 0.8559 | 0.8412 | 0.8339 | 0.8779 |
| 17 | forensic_xgb_default_branch_ABCD_f100 | xgboost | Branches_ABC_LBPD_MFR | 0.9363 | 0.9855 | 0.8477 | 0.7954 | 0.7693 | 0.9260 |
| 18 | forensic_xgb_default_branch_ABCD_pca42_f100 | xgboost | Branches_ABC_LBPD_MFR / PCA42 | 0.9359 | 0.9855 | 0.8577 | 0.8607 | 0.8622 | 0.8533 |
| 19 | forensic_xgb_default_branch_ABE_pca45_f100 | xgboost | Branches_ABE / PCA45 | 0.9357 | 0.9845 | 0.8591 | 0.8886 | 0.9034 | 0.8148 |
| 20 | forensic_xgb_default_branch_AB_pca32_f100 | xgboost | Branches_AB / PCA32 | 0.9356 | 0.9854 | 0.8522 | 0.8342 | 0.8251 | 0.8793 |
| 21 | forensic_xgb_default_branch_AB_f100 | xgboost | Branches_AB | 0.9334 | 0.9848 | 0.8537 | 0.8348 | 0.8254 | 0.8819 |
| 22 | forensic_logreg_default_b111_r256_f50 | logistic_regression | Full111 | 0.9283 | 0.9828 | 0.8517 | 0.8671 | 0.8748 | 0.8285 |
| 23 | forensic_logreg_default_b111_r256_f75 | logistic_regression | Full111 | 0.9276 | 0.9826 | 0.8522 | 0.8591 | 0.8626 | 0.8419 |
| 24 | forensic_logreg_default_b111_r256_f100 | logistic_regression | Full111 | 0.9267 | 0.9824 | 0.8517 | 0.8602 | 0.8644 | 0.8391 |
| 25 | forensic_xgb_default_b32_r256_f100 | xgboost | Budget32 | 0.9163 | 0.9810 | 0.8354 | 0.8050 | 0.7898 | 0.8809 |
| 26 | forensic_xgb_default_branch_A_pca25_f100 | xgboost | Branches_A / PCA25 | 0.9155 | 0.9803 | 0.8255 | 0.8594 | 0.8763 | 0.7748 |
| 27 | forensic_xgb_default_branch_A_pca17_f100 | xgboost | Branches_A / PCA17 | 0.9123 | 0.9793 | 0.8243 | 0.7992 | 0.7866 | 0.8621 |
| 28 | forensic_catboost_default_b32_r256_f100 | catboost | Budget32 | 0.9118 | 0.9796 | 0.8331 | 0.8158 | 0.8071 | 0.8591 |
| 29 | forensic_xgb_default_branch_A_f100 | xgboost | Branches_A | 0.9066 | 0.9778 | 0.8209 | 0.8135 | 0.8098 | 0.8320 |
| 30 | forensic_logreg_default_b64_r256_f100 | logistic_regression | Budget64 | 0.9054 | 0.9775 | 0.8145 | 0.8526 | 0.8716 | 0.7575 |
| 31 | forensic_logreg_default_branch_ABE_f100 | logistic_regression | Branches_ABE | 0.9009 | 0.9724 | 0.8314 | 0.8609 | 0.8757 | 0.7871 |
| 32 | forensic_logreg_default_b111_pca83_r256_f100 | logistic_regression | Full111 / PCA83 | 0.8983 | 0.9739 | 0.8207 | 0.8438 | 0.8553 | 0.7860 |
| 33 | forensic_logreg_default_branch_AB_f100 | logistic_regression | Branches_AB | 0.8923 | 0.9735 | 0.8101 | 0.8066 | 0.8049 | 0.8152 |
| 34 | forensic_logreg_default_branch_ABE_pca67_f100 | logistic_regression | Branches_ABE / PCA67 | 0.8886 | 0.9680 | 0.8155 | 0.8549 | 0.8745 | 0.7565 |
| 35 | forensic_logreg_default_branch_ABCD_pca63_f100 | logistic_regression | Branches_ABC_LBPD_MFR / PCA63 | 0.8864 | 0.9727 | 0.7912 | 0.8430 | 0.8689 | 0.7135 |
| 36 | forensic_logreg_default_branch_AB_pca48_f100 | logistic_regression | Branches_AB / PCA48 | 0.8861 | 0.9715 | 0.8012 | 0.8273 | 0.8403 | 0.7620 |
| 37 | forensic_logreg_default_branch_ABCD_f100 | logistic_regression | Branches_ABC_LBPD_MFR | 0.8850 | 0.9722 | 0.7973 | 0.8289 | 0.8447 | 0.7499 |
| 38 | forensic_logreg_default_b111_pca55_r256_f100 | logistic_regression | Full111 / PCA55 | 0.8824 | 0.9699 | 0.7970 | 0.8307 | 0.8475 | 0.7465 |
| 39 | forensic_logreg_default_branch_AB_pca32_f100 | logistic_regression | Branches_AB / PCA32 | 0.8807 | 0.9700 | 0.7893 | 0.7426 | 0.7193 | 0.8593 |
| 40 | forensic_logreg_default_branch_ABCD_pca42_f100 | logistic_regression | Branches_ABC_LBPD_MFR / PCA42 | 0.8766 | 0.9695 | 0.7838 | 0.8300 | 0.8531 | 0.7145 |
| 41 | forensic_logreg_default_branch_ABE_pca45_f100 | logistic_regression | Branches_ABE / PCA45 | 0.8740 | 0.9642 | 0.7872 | 0.8572 | 0.8922 | 0.6821 |
| 42 | forensic_logreg_default_branch_A_f100 | logistic_regression | Branches_A | 0.8651 | 0.9663 | 0.7753 | 0.7962 | 0.8066 | 0.7440 |
| 43 | forensic_xgb_default_branch_E_pca19_f100 | xgboost | Branches_E / PCA19 | 0.8628 | 0.9648 | 0.7795 | 0.7751 | 0.7729 | 0.7860 |
| 44 | forensic_logreg_default_branch_A_pca25_f100 | logistic_regression | Branches_A / PCA25 | 0.8624 | 0.9656 | 0.7704 | 0.7469 | 0.7351 | 0.8056 |
| 45 | forensic_logreg_default_branch_A_pca17_f100 | logistic_regression | Branches_A / PCA17 | 0.8620 | 0.9644 | 0.7736 | 0.7428 | 0.7274 | 0.8199 |
| 46 | forensic_catboost_default_b16_r256_f100 | catboost | Budget16 | 0.8606 | 0.9645 | 0.7637 | 0.7316 | 0.7156 | 0.8117 |
| 47 | forensic_xgb_default_b16_r256_f100 | xgboost | Budget16 | 0.8604 | 0.9648 | 0.7540 | 0.6808 | 0.6442 | 0.8639 |
| 48 | forensic_logreg_default_b32_r256_f100 | logistic_regression | Budget32 | 0.8571 | 0.9614 | 0.7705 | 0.8262 | 0.8540 | 0.6871 |
| 49 | forensic_xgb_default_branch_E_f100 | xgboost | Branches_E | 0.8549 | 0.9627 | 0.7753 | 0.7580 | 0.7494 | 0.8011 |
| 50 | forensic_xgb_default_branch_C_LBP_pca12_f100 | xgboost | Branches_C_LBP / PCA12 | 0.8420 | 0.9609 | 0.7596 | 0.7139 | 0.6911 | 0.8280 |
| 51 | forensic_xgb_default_branch_C_LBP_f100 | xgboost | Branches_C_LBP | 0.8317 | 0.9572 | 0.7440 | 0.6600 | 0.6181 | 0.8700 |
| 52 | forensic_xgb_default_branch_E_pca13_f100 | xgboost | Branches_E / PCA13 | 0.8305 | 0.9542 | 0.7493 | 0.7423 | 0.7388 | 0.7599 |
| 53 | forensic_logreg_default_b16_r256_f100 | logistic_regression | Budget16 | 0.8110 | 0.9474 | 0.6955 | 0.5711 | 0.5089 | 0.8820 |
| 54 | forensic_xgb_default_branch_B_f100 | xgboost | Branches_B | 0.8108 | 0.9535 | 0.7304 | 0.7513 | 0.7618 | 0.6989 |
| 55 | forensic_xgb_default_branch_C_LBP_pca8_f100 | xgboost | Branches_C_LBP / PCA8 | 0.8062 | 0.9508 | 0.7104 | 0.6014 | 0.5469 | 0.8739 |
| 56 | forensic_xgb_default_branch_B_pca22_f100 | xgboost | Branches_B / PCA22 | 0.8047 | 0.9521 | 0.7335 | 0.6832 | 0.6580 | 0.8091 |
| 57 | forensic_xgb_default_branch_B_pca15_f100 | xgboost | Branches_B / PCA15 | 0.7938 | 0.9497 | 0.7190 | 0.6691 | 0.6441 | 0.7939 |
| 58 | forensic_logreg_default_branch_E_f100 | logistic_regression | Branches_E | 0.7712 | 0.9205 | 0.7234 | 0.7899 | 0.8231 | 0.6237 |
| 59 | forensic_logreg_default_branch_C_LBP_pca12_f100 | logistic_regression | Branches_C_LBP / PCA12 | 0.7680 | 0.9350 | 0.7045 | 0.6488 | 0.6209 | 0.7881 |
| 60 | forensic_logreg_default_branch_C_LBP_f100 | logistic_regression | Branches_C_LBP | 0.7674 | 0.9362 | 0.7038 | 0.6620 | 0.6410 | 0.7665 |
| 61 | forensic_logreg_default_branch_E_pca19_f100 | logistic_regression | Branches_E / PCA19 | 0.7531 | 0.9145 | 0.7044 | 0.7861 | 0.8269 | 0.5820 |
| 62 | forensic_catboost_default_b8_r256_f100 | catboost | Budget8 | 0.7404 | 0.9255 | 0.6637 | 0.6537 | 0.6487 | 0.6787 |
| 63 | forensic_logreg_default_branch_E_pca13_f100 | logistic_regression | Branches_E / PCA13 | 0.7373 | 0.9124 | 0.6855 | 0.7296 | 0.7517 | 0.6193 |
| 64 | forensic_logreg_default_branch_B_f100 | logistic_regression | Branches_B | 0.7314 | 0.9293 | 0.6575 | 0.5235 | 0.4564 | 0.8587 |
| 65 | forensic_xgb_default_b8_r256_f100 | xgboost | Budget8 | 0.7288 | 0.9218 | 0.6510 | 0.7147 | 0.7465 | 0.5556 |
| 66 | forensic_logreg_default_branch_B_pca15_f100 | logistic_regression | Branches_B / PCA15 | 0.7270 | 0.9274 | 0.6556 | 0.5241 | 0.4583 | 0.8529 |
| 67 | forensic_logreg_default_branch_B_pca22_f100 | logistic_regression | Branches_B / PCA22 | 0.7263 | 0.9274 | 0.6528 | 0.5179 | 0.4505 | 0.8551 |
| 68 | forensic_logreg_default_branch_C_LBP_pca8_f100 | logistic_regression | Branches_C_LBP / PCA8 | 0.7179 | 0.9210 | 0.6521 | 0.5348 | 0.4762 | 0.8280 |
| 69 | forensic_logreg_default_b8_r256_f100 | logistic_regression | Budget8 | 0.7071 | 0.9115 | 0.6432 | 0.6873 | 0.7094 | 0.5769 |
| 70 | forensic_xgb_default_branch_D_MFR_f100 | xgboost | Branches_D_MFR | 0.6116 | 0.8755 | 0.5829 | 0.5338 | 0.5093 | 0.6565 |
| 71 | forensic_xgb_default_branch_D_MFR_pca2_f100 | xgboost | Branches_D_MFR / PCA2 | 0.5996 | 0.8715 | 0.5723 | 0.6659 | 0.7127 | 0.4319 |
| 72 | forensic_xgb_default_branch_D_MFR_pca3_f100 | xgboost | Branches_D_MFR / PCA3 | 0.5988 | 0.8684 | 0.5742 | 0.6298 | 0.6576 | 0.4908 |
| 73 | forensic_logreg_default_branch_D_MFR_f100 | logistic_regression | Branches_D_MFR | 0.5923 | 0.8614 | 0.5671 | 0.7563 | 0.8509 | 0.2833 |
| 74 | forensic_logreg_default_branch_D_MFR_pca2_f100 | logistic_regression | Branches_D_MFR / PCA2 | 0.5910 | 0.8624 | 0.5698 | 0.6617 | 0.7076 | 0.4320 |
| 75 | forensic_logreg_default_branch_D_MFR_pca3_f100 | logistic_regression | Branches_D_MFR / PCA3 | 0.5848 | 0.8548 | 0.5682 | 0.7291 | 0.8096 | 0.3268 |
