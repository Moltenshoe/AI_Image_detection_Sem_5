from scipy.stats import spearmanr
import json, pandas as pd, numpy as np, phase7_tables as T
OUT="outputs/phase7_test_evaluation_v1"; ROOT="outputs/forensic_matrix_phase6_v1"
t=T.t; v=T.v; g=T.g
report=f"""# Phase 7 - Final Test Evaluation of the 75 Forensic Experiments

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

{T.table_top}

### Top 5 by test PR-AUC

{T.table_pr}

### Test bottom 5

{T.table_bottom}

## 5. Best validation performers vs test

Ranking below uses the Phase 6 canonical validation metric (`threshold_sel_2700` ROC-AUC), not test. Test results are shown only for comparison.

{T.table_val}

The two TinyMLP models were strongest in validation and remained strongest on test, but both lost about 0.03 ROC-AUC. The validation-to-test rank correlation is high (Spearman **0.981** for `threshold_sel` AUC and **0.981** for full-validation AUC), so validation ranking is broadly preserved even though absolute scores fall.

## 6. Model-family comparison

{T.table_fam}

**Important:** these means are over each family Phase 6 matrix composition, not a matched factorial comparison. XGBoost and LogReg each include 16 branch and 18 PCA variants, while CatBoost has only budget/fraction runs. On the matched full-feature 111 (b111) configurations, test ROC-AUC is: MLP-small 0.9616, MLP-large 0.9609, XGBoost 0.9422, CatBoost 0.9409, LogReg 0.9283.

## 7. Phase 6 groups

{T.table_grp}

## 8. Feature representations, branches, and PCA

{T.table_rep}

The full 111-feature representation is strongest on average. PCA83 is effectively lossless for XGBoost on test (0.9496 vs 0.9422 for plain b111), and branch subsets AB/ABE/ABCD remain competitive. The D_MFR branch is near chance (0.59-0.61 AUC), consistent with its weak validation signal and with multiple-JPEG-residual features carrying little independent class information.

## 9. Per-generator performance

Each generator row compares that generator 7,500 images against the 7,500 real test images. FPR is shared across generators within an experiment because the same real set and threshold are used.

{T.table_gen}

**Findings:** SDXL is consistently the easiest generator (mean AUC 0.8969); DALL-E3 (0.8122) and SD2.1 (0.8053) are hardest. DALL-E3 is the worst generator for 38/75 experiments and SD2.1 for 25/75. The mean within-experiment generator AUC spread is **0.146**, so aggregate AUC hides substantial generator-specific dependence.

## 10. Validation-to-test generalization

### Aggregate gaps (test minus validation, full 9,000-row validation)

{T.table_gap}

- Mean ROC-AUC drop: **0.0272** (median 0.0275).
- Mean PR-AUC drop: **0.0079**; PR is buffered by the high 5:1 prevalence and high baseline.
- Mean balanced-accuracy drop: **0.0336**.
- **30/75** experiments lost at least 0.03 ROC-AUC; **3/75** lost at least 0.05; only **1/75** improved (by 0.0006).
- **51/75** meet the broader substantial flag (AUC drop >= 0.03 or BA drop >= 0.03).
- Threshold portability is reasonable: mean validation FPR 0.209 versus test FPR 0.220, while mean recall falls 0.824 to 0.767. The dominant issue is harder positives, not a wholesale threshold shift.

### Largest AUC degradations

{T.table_worst}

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

{T.table_full}
"""
open(f"{OUT}/final_report.md","w",encoding="utf-8").write(report)
summary={"phase":7,"status":"completed","counts":{"requested":75,"completed":75,"failed":0,"skipped":0,"not_started":0},"runtime":{"wall_sec":1312.039277791977,"feature_extraction_sec":1260.2327163219452,"cached_eval_total_sec":39.311989068984985,"cached_eval_mean_sec":0.5312430955268241},"resources":T.run["resources"],"test_population":{"total":45000,"real":7500,"ai":37500,"generators":T.ver["generator_counts"]},"metrics_summary":{"roc_auc_mean":float(t.roc_auc.mean()),"roc_auc_median":float(t.roc_auc.median()),"roc_auc_min":float(t.roc_auc.min()),"roc_auc_max":float(t.roc_auc.max()),"pr_auc_mean":float(t.pr_auc.mean()),"pr_auc_median":float(t.pr_auc.median()),"balanced_accuracy_mean":float(t.balanced_accuracy.mean()),"accuracy_mean":float(t.accuracy.mean()),"precision_mean":float(t.precision.mean()),"recall_mean":float(t.recall.mean()),"specificity_mean":float(t.specificity.mean()),"f1_mean":float(t.f1_score.mean())},"top_by_test_roc_auc":t.head(10)[["experiment_id","architecture","roc_auc","pr_auc","balanced_accuracy"]].to_dict("records"),"top_by_test_pr_auc":t.nlargest(10,"pr_auc")[["experiment_id","architecture","roc_auc","pr_auc"]].to_dict("records"),"family_test_means":T.fam.to_dict("records"),"group_test_means":T.grp.to_dict("records"),"representation_test_means":T.rep.to_dict("records"),"generator_test_means":T.gen.to_dict("records"),"generalization":{"mean_delta_roc_auc":float(v.delta_roc_auc.mean()),"median_delta_roc_auc":float(v.delta_roc_auc.median()),"mean_delta_pr_auc":float(v.delta_pr_auc.mean()),"mean_delta_balanced_accuracy":float(v.delta_balanced_accuracy.mean()),"auc_drop_ge_0_03":int((v.auc_drop>=0.03).sum()),"substantial_degradation":int(v.substantial_degradation.sum()),"spearman_val_thrsel_vs_test":float(spearmanr(T.m.roc_auc_threshold_sel,T.m.roc_auc).statistic)},"verification":T.ver,"winner_claim":"none - comparative final evaluation only"}
json.dump(summary,open(f"{OUT}/evaluation_summary.json","w"),indent=2)
print("report chars",len(report))