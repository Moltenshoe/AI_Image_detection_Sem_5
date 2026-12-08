# Phase 9 — Training Dynamics, Generalisation and Documentation Audit

**Status:** COMPLETE  
**Date:** 2026-12-06  
**Scope:** read-only audit of the three leading Phase 6 forensic experiments on the complete 45,000-image Defactify test split. No model was trained, fine-tuned, recalibrated or modified.  
**Primary models:** `forensic_mlp_small_b111_r256_f100`, `forensic_mlp_large_b111_r256_f100`, `forensic_xgb_default_b111_pca83_r256_f100`  
**Frozen thresholds:** 0.7944972417902025, 0.9156496053698541, 0.8845131457329034  
**Evidence base:** Phase 6 checkpoints/histories, Phase 7 test predictions, Phase 8 train predictions, and the Phase 4 96,000-image scan.  
**Audit outputs:** `outputs/phase9_training_dynamics_audit_v1/`  

---

## 1. Executive summary

### 1.1 Is there overfitting?

| Model | In-sample ROC-AUC | Validation ROC-AUC | Test ROC-AUC | Train→val AUC gap | Val→test AUC gap | Overfitting verdict |
|---|---:|---:|---:|---:|---:|---|
| MLP-small | 0.9961 | 0.9909 | 0.9616 | 0.0052 | **0.0293** | No strong optimisation overfit in the recorded loss curves; the large test loss is not explained by the small train→validation gap. |
| MLP-large | 0.9990 | 0.9940 | 0.9609 | 0.0050 | **0.0331** | Mild overfitting after epoch 28: validation loss rises while training loss keeps falling. The best-loss checkpoint limits the damage, but does not remove the test gap. |
| XGB-PCA83 | 0.9974 | 0.9683 | 0.9496 | **0.0291** | 0.0187 | No validation-loss overfitting: validation log-loss was still falling at round 299 and early stopping never triggered. The train→validation gap is the largest of the three, but it is not the main cause of the test result. |

The validation-to-test AUC gaps are **5.6×**, **6.6×** and **0.64×** the train-to-validation gaps. The first two models therefore lose substantially more ranking performance between validation and test than between fitting and validation. This is inconsistent with optimisation overfitting as the dominant explanation. The XGBoost pattern is different: it has a larger fitting gap but a smaller validation-to-test gap, consistent with a model that is still fitting rather than one that has overfit to the point of early stopping.

### 1.2 What causes the validation-to-test degradation?

The evidence supports a **combination, dominated by class-conditional score shift and generator-specific difficulty, with a smaller operating-threshold contribution**. Overfitting is present but secondary.

1. **Class-conditional score shift is directly observable.** For the MLP models the lower tail of AI scores collapses on test while the median remains near 1.0: MLP-small AI mean falls from 0.9755 to 0.8995 (median 0.99946→0.99857); MLP-large falls from 0.9833 to 0.8962. For XGB-PCA83 the main change is upward movement of real-image scores (mean 0.3327→0.3901, median 0.2382→0.3363), with a smaller AI downward shift (0.9471→0.9296). Both directions increase errors at a fixed threshold.
2. **Same-generator test subsets are harder than their validation counterparts.** This is not unseen-generator failure because every test generator was present in training. The largest validation→test AUC drops are Midjourney for both MLPs (0.9939→0.9265 and 0.9958→0.9186) and DALL-E3/SD2.1 for XGB-PCA83 (0.9572→0.8983 and 0.9345→0.9235). The generator-specific changes are much larger than the aggregate threshold effect.
3. **The frozen threshold contributes only a small part of the balanced-accuracy loss.** A retrospective test-label oracle threshold would recover only **+0.0016** (MLP-small), **+0.0068** (MLP-large) and **+0.0061** (XGB-PCA83) balanced accuracy. Those oracle thresholds were computed only to size the threshold component; they were not selected, saved as candidates, or used for inference.
4. **Overfitting contributes, especially for MLP-large after epoch 28, but cannot explain the test gap.** The test degradation is larger than the fitting gap for both MLPs, and the XGB model was still improving on validation loss.
5. **No test-label leakage, test fitting or test threshold tuning was found.** Thresholds were selected on `threshold_sel_2700` (2,700 validation rows) and applied unchanged. Phase 7 independently verified 75/75 threshold, checkpoint and feature-order contracts.

### 1.3 Most reliable current candidate

**MLP-small is the leading current candidate for a balanced operating point, not a statistically established winner.** It has the highest test ROC-AUC (0.9616); at the frozen threshold it also has the highest accuracy (0.8731), balanced accuracy (0.8977), and AI recall (0.8608). MLP-large has the highest PR-AUC (0.9919), precision (0.9886), and specificity / lowest FPR (FPR 0.0476); XGB-PCA83 is lower on these aggregate endpoint metrics but has the smallest validation-to-test AUC gap. The observed MLP-small minus MLP-large AUC difference is +0.000697; its unadjusted 95% percentile paired-bootstrap interval is [−0.000236, +0.001567], with an approximate sign-tail value of 0.156. This interval crosses zero, so the comparison is inconclusive about an AUC difference; it does **not** establish equivalence. Against XGB-PCA83, the observed difference is +0.012026 (unadjusted 95% interval [+0.010155, +0.014055]). See `statistical_comparison_method.json` for method, assumptions and limitations.

**MLP-large is preferable only if false positives are much more costly than false negatives.** It has the lowest test FPR (0.0476) and highest test PR-AUC (0.9919), but its frozen operating point misses 17.2% of AI images.

**XGB-PCA83 is the most stable from validation to test in AUC terms** (gap 0.0187), but its absolute test AUC (0.9496) and balanced accuracy (0.8737) are lower, its real-image scores are visibly shifted upward, and 5.18% of all test scores lie within ±0.02 of its frozen threshold. Stability alone does not make it the best candidate.

These are comparative statements on the existing test split, not an unbiased model-selection result. The test split has now informed reporting and therefore cannot be treated as an untouched confirmatory set for any future choice among these three models.

### 1.4 Hardest generators

The hardest generator depends on the model, which is itself evidence of generator-specific decision behaviour:

- **MLP-small:** Midjourney is worst (AUC 0.9265; FNR 25.1%, 1,886 FN), followed by DALL-E3 (0.9415; 18.5%, 1,390 FN).
- **MLP-large:** Midjourney is worst (AUC 0.9186; FNR 27.8%, 2,086 FN), followed by DALL-E3 (0.9512; 19.5%, 1,462 FN) and SD2.1 (0.9593; 23.3%, 1,746 FN).
- **XGB-PCA83:** DALL-E3 is worst (AUC 0.8983; FNR 32.0%, 2,397 FN), followed by SD2.1 (0.9235; 26.9%, 2,020 FN). Midjourney is comparatively easy for this model (0.9640; 12.2%).

Across the three models, **DALL-E3 is the most consistently difficult generator**; **Midjourney** is the dominant failure mode for the MLP family; **SD2.1** is the second major failure mode for MLP-large and XGB-PCA83.

### 1.5 Error complementarity

The three models are correlated but not redundant. Test-score Spearman correlations are 0.948 (MLP-small vs MLP-large), 0.822 (MLP-small vs XGB-PCA83) and 0.789 (MLP-large vs XGB-PCA83). Binary-error phi correlations are 0.737, 0.418 and 0.359. The union of errors is 7,699 / 9,429 / 10,531 for the three pairs, against 5,710 / 6,805 / 6,834 individual errors. **2,588 test images are missed by all three models**; 520 / 527 / 2,228 images are classified correctly only by MLP-small / MLP-large / XGB-PCA83 respectively.

A simple diagnostic majority vote at the three frozen thresholds reaches balanced accuracy 0.9003, and the mean of the three raw scores reaches ROC-AUC 0.9684. These are **post-hoc test diagnostics only**, not a trained or validated fusion model, and no fusion threshold has been selected. They show that complementary information exists; they do not justify deploying a fusion rule.

### 1.6 Documentation

The main project-status documents were **stale**, not architecturally wrong. They still reported 44/44 forensic experiments, described the 45,000-image test evaluation as pending, and did not record Phase 7/8/9 results. The actual registry contains **75 forensic experiments**, and Phase 7 completed **75/75 test evaluations**. The MLP architecture descriptions matched the source. The audit found one **reporting defect**: XGBoost's `training_history.json` contains one pseudo-epoch, `train_loss = NaN` and `best_epoch = 0`, even though the model used 300 boosting rounds with `best_iteration = 299`. This is a metadata/reporting issue, not evidence that the first boosting round was selected.

---

## 2. Evidence, protocol and reproducibility

### 2.1 Population and isolation

| Check | Result |
|---|---|
| Training population | 42,000 rows: 7,000 real / 35,000 AI; 7,000 per generator; identity hash `1c88eebe884096e2` |
| Training fraction | 1.0 for all three models |
| Validation | 9,000 rows; checkpoint/early-stopping monitor uses `ae_val` = 3,600 rows; threshold selection uses `threshold_sel` = 2,700 rows |
| Test | 45,000 rows: 7,500 real / 37,500 AI; 7,500 per generator |
| Test-row reuse in Phase 8 | None; Phase 8 used only `train` predictions |
| Threshold provenance | 75/75 from `threshold_sel_2700`, balanced-accuracy criterion, frozen before test |
| Checkpoint used | `best_checkpoint.pt` only; no last-checkpoint fallback |
| Test inference isolation | Pixels → features → score; labels attached only after scoring |

The Phase 8 verification file independently recomputed the three in-sample metric sets with zero discrepancies, and Phase 7 verified all 75 checkpoint/feature/threshold contracts. The Phase 9 audit reproduced the headline metric values from the prediction tables (Tables 2 and 6).

### 2.2 Duplicate and contamination limits

Phase 7's pre-evaluation audit found 12 exact pixel-hash duplicate groups crossing splits, corresponding to **9 test rows (0.020%)**; 10 test rows (0.022%) in 256-bit dHash groups; and 6,410 near-duplicate pairs within test. No test image IDs were duplicated and no sample was removed. This overlap is too small to explain aggregate performance but is a documented limitation, especially for a memorising model.

No caption, filename, path, generator label or dataset metadata is used as a model input. Captions are heavily reused across classes/splits in Defactify; this was treated as a dataset property and excluded from the detector.

### 2.3 What was and was not done

- No model training, fine-tuning, early-stopping change, threshold change, feature refit or prediction regeneration.
- No source code, config, checkpoint, dataset, threshold or historical output was modified.
- Per-epoch AUC/accuracy were **not logged** by the Phase 6 trainers. They cannot be reconstructed without retraining, so this audit uses recorded losses and best-checkpoint train/validation/test metrics. This is a genuine evidence limitation, not a missing analysis step.
- The test-optimal thresholds in `tables/threshold_diagnostic.csv` are retrospective diagnostics only. They are not selected thresholds and are not used in any reported deployment metric.

---

## 3. Training dynamics

### 3.1 Recorded schedules

| Model | Parameters | Recorded schedule | Best checkpoint | Early stopping | Best val loss | Final val loss | Δ final−best |
|---|---:|---|---|---|---:|---:|---:|
| MLP-small | 9,473 | 40 epochs, batch 128, AdamW lr 1e-3, wd 1e-4 | epoch 37 | Not triggered (max epochs) | 0.082775 | 0.087620 | +0.004845 (5.9%) |
| MLP-large | 70,785 | 37 epochs, batch 128, AdamW lr 1e-3, wd 1e-4 | epoch 28 | Triggered at epoch 36 (patience 8) | 0.072820 | 0.078833 | +0.006013 (8.3%) |
| XGB-PCA83 | 300 trees, 16,133 leaves | 300 boosting rounds, depth 6, lr 0.05, subsample 0.8, colsample 0.8 | round 299 (all trees) | Not triggered (50-round patience) | 0.157824 | 0.157824 | 0.000000 |

All MLP runs used the same architecture contract: `Linear → BatchNorm1d → ReLU → Dropout(0.2)`, with registered train-only `feature_mean`/`feature_std` buffers inside `forward()`. The small model has hidden widths 64/32; the large model 256/128/64. The optimiser is AdamW and the loss is `BCEWithLogitsLoss`.

Checkpoint selection monitored **BCE validation loss on the 3,600-row `ae_val` partition**, not full-validation AUC or balanced accuracy. Full 9,000-row validation metrics were computed only after training. This is important when interpreting the loss curves: the model was selected for log-loss on a subset, not for the final operating metric.

### 3.2 MLP-small

The training loss fell from 0.3345 to 0.0868 and plateaued in the last ten epochs. Validation loss reached its minimum of 0.082775 at epoch 37 and was 0.087620 at epoch 39. There was no sustained validation-loss rise, and early stopping did not trigger because the 40-epoch budget ended with only two non-improving epochs.

At the selected checkpoint, train loss was 0.089098 and validation loss 0.082775. The train loss being slightly higher than validation loss is expected because dropout is active during training and disabled for validation; the absolute levels should not be read as a clean overfitting gap. The meaningful evidence is the plateau and the small train→validation metric gap.

### 3.3 MLP-large

Validation loss reached 0.072820 at epoch 28. Training continued to fall from 0.056848 at epoch 28 to 0.046461 at epoch 36, while validation loss rose to 0.078833. The learning rate was reduced from 1e-3 to 5e-4 at epoch 22 and to 2.5e-4 at epoch 33. Training stopped at epoch 36 after eight non-improving epochs.

This is the clearest optimisation-overfitting signal in the study: after epoch 28 the model continued to fit the training set while its holdout log-loss worsened. The best-loss checkpoint was correctly saved and used. The overfitting is **mild, not catastrophic**, and it does not explain why test AUC is 0.033 below validation AUC.

### 3.4 XGB-PCA83

Validation log-loss fell from 0.4371 at round 0 to 0.1578 at round 299, with three negligible upticks (maximum +0.00007). `best_iteration` is 299 and `num_boosted_rounds` is 300, so early stopping never triggered and the model uses the full 300-tree ensemble. The validation curve is still decreasing at the end; a longer schedule might reduce validation loss further, but that is a hypothesis, not a demonstrated improvement.

The persisted training history is not a faithful learning curve: it has one row (`epoch=0`, `train_loss=NaN`) and `best_epoch=0`, while the booster contains 300 trees and `best_iteration=299`. The checkpoint's `best_val_loss` is correct and matches the final booster value. Downstream readers should use `booster.best_iteration` and the checkpoint's model, not the single history row, to describe XGBoost training.

### 3.5 Existing data-fraction evidence (secondary)

Phase 6 also contains a separate **full-111-feature XGBoost** fraction series. It is not the PCA83 candidate, but it is the only existing training-size evidence for this model family:

| Training fraction | Validation AUC | Test AUC | Test BA |
|---:|---:|---:|---:|
| 50% | 0.9704 | 0.9458 | 0.8720 |
| 75% | 0.9748 | 0.9449 | 0.8574 |
| 100% | 0.9752 | 0.9422 | 0.8689 |

Validation AUC improves with more data, while test AUC does not. This is consistent with the validation/test mismatch found for the three candidates, but the experiment differs in feature representation and threshold, so it is supporting evidence only, not a causal data-scaling result.

---

## 4. Generalisation decomposition

### 4.1 Headline metrics and gaps

| Model | Split | ROC-AUC | PR-AUC | Balanced accuracy | Recall (AI) | FPR (real) |
|---|---|---:|---:|---:|---:|---:|
| MLP-small | train | 0.9961 | 0.9992 | 0.9709 | 0.9713 | 0.0296 |
| MLP-small | validation | 0.9909 | 0.9979 | 0.9543 | 0.9673 | 0.0587 |
| MLP-small | test | 0.9616 | 0.9917 | 0.8977 | 0.8608 | 0.0653 |
| MLP-large | train | 0.9990 | 0.9998 | 0.9832 | 0.9719 | 0.0056 |
| MLP-large | validation | 0.9940 | 0.9987 | 0.9633 | 0.9607 | 0.0340 |
| MLP-large | test | 0.9609 | 0.9919 | 0.8902 | 0.8281 | 0.0476 |
| XGB-PCA83 | train | 0.9974 | 0.9995 | 0.9536 | 0.9121 | 0.0049 |
| XGB-PCA83 | validation | 0.9683 | 0.9925 | 0.9088 | 0.8849 | 0.0673 |
| XGB-PCA83 | test | 0.9496 | 0.9886 | 0.8737 | 0.8353 | 0.0879 |

The confusion counts at the frozen thresholds are: MLP-small TN 7,010 / FP 490 / FN 5,220 / TP 32,280; MLP-large 7,143 / 357 / 6,448 / 31,052; XGB-PCA83 6,841 / 659 / 6,175 / 31,325.

### 4.2 Class-conditional score shift

| Model | Class | Validation mean | Test mean | Δ mean | Validation median | Test median | KS statistic |
|---|---|---:|---:|---:|---:|---:|---:|
| MLP-small | Real | 0.1373 | 0.1522 | +0.0149 | 0.0243 | 0.0285 | 0.0404 |
| MLP-small | AI | 0.9755 | 0.8995 | −0.0760 | 0.99946 | 0.99857 | 0.1537 |
| MLP-large | Real | 0.1256 | 0.1375 | +0.0119 | 0.0097 | 0.0113 | 0.0308 |
| MLP-large | AI | 0.9833 | 0.8962 | −0.0871 | 0.99988 | 0.99950 | 0.1770 |
| XGB-PCA83 | Real | 0.3327 | 0.3901 | +0.0574 | 0.2382 | 0.3363 | 0.0912 |
| XGB-PCA83 | AI | 0.9471 | 0.9296 | −0.0175 | 0.9824 | 0.9761 | 0.0820 |

For the MLP models the mean AI score falls much more than the median. The bulk of AI images remains near 1.0, but a subset moves into the low-score tail. That tail produces most of the new false negatives. For XGB-PCA83 the real-image distribution shifts upward substantially, explaining the FPR increase from 0.0673 to 0.0879; the AI distribution shifts down modestly.

This is not a threshold artefact: the AUC (rank-based) falls by 0.0293 / 0.0331 / 0.0187. It is also not a class-prior artefact: test class proportions are the same 1:5 as training and validation.

### 4.3 Generator-specific validation→test changes

| Generator | MLP-small val AUC | MLP-small test AUC | MLP-large val AUC | MLP-large test AUC | XGB val AUC | XGB test AUC |
|---|---:|---:|---:|---:|---:|---:|
| SD2.1 | 0.9802 | 0.9642 | 0.9860 | 0.9593 | 0.9345 | 0.9235 |
| SDXL | 0.9976 | 0.9932 | 0.9991 | 0.9930 | 0.9912 | 0.9901 |
| SD3 | 0.9940 | 0.9826 | 0.9963 | 0.9823 | 0.9768 | 0.9720 |
| DALL-E3 | 0.9889 | 0.9415 | 0.9929 | 0.9512 | 0.9572 | 0.8983 |
| Midjourney | 0.9939 | 0.9265 | 0.9958 | 0.9186 | 0.9816 | 0.9640 |

SDXL is stable and easy for all three models. The degradation is concentrated in Midjourney for the MLPs and in DALL-E3/SD2.1 for XGBoost. The same generator labels are present in training, so this is **not evidence of unseen-generator generalisation**. It indicates that the validation and test samples differ in their score behaviour even within a generator, or that the models rely on generator-specific cues whose prevalence differs between splits.

The within-model spread of generator AUC on test is large: MLP-small 0.9265–0.9932 (range 0.0667), MLP-large 0.9186–0.9930 (0.0744), XGB-PCA83 0.8983–0.9901 (0.0918). The between-generator variance of AI logits is also large (eta-squared 0.225, 0.255 and 0.270 respectively), confirming that generator identity is strongly associated with score level. That is consistent with generator fingerprints or generator-specific calibration; it does not prove that the models use an illegitimate shortcut.

### 4.4 Threshold contribution

| Model | Validation FPR | Test FPR | Validation recall | Test recall | BA at frozen test | Retrospective test-oracle BA | Recoverable by threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP-small | 0.0587 | 0.0653 | 0.9673 | 0.8608 | 0.8977 | 0.8994 | +0.0016 |
| MLP-large | 0.0340 | 0.0476 | 0.9607 | 0.8281 | 0.8902 | 0.8971 | +0.0068 |
| XGB-PCA83 | 0.0673 | 0.0879 | 0.8849 | 0.8353 | 0.8737 | 0.8798 | +0.0061 |

Threshold selection used 2,700 validation rows and maximised balanced accuracy. The frozen threshold was applied unchanged to test. The test-oracle column is a **retrospective upper bound** computed from test labels to quantify how much of the BA loss could in principle be removed by moving the threshold; it is not a deployable threshold and was not used to change anything.

The threshold component is real but small relative to the AUC/ranking loss. It is larger for XGB-PCA83 because its scores are less saturated: 5.18% of test scores are within ±0.02 of its threshold, 14.3% within ±0.05, versus 0.96%/2.44% for MLP-small and 1.99%/5.54% for MLP-large. Operating-point choice matters most for XGB-PCA83 even though its oracle BA gain is modest.

### 4.5 Causal interpretation

The evidence supports the following ordering of contributions, but not exact percentages:

1. **Class-conditional score shift / covariate shift** on the fixed test split (largest and directly observed).
2. **Generator-specific difficulty and calibration** (large same-generator val→test changes; strong generator-score association).
3. **Mild optimisation overfitting** for MLP-large after epoch 28; weak/none for MLP-small; not the early-stopping mode for XGB-PCA83.
4. **Threshold selection on 2,700 rows** (small BA effect, but operationally relevant for XGB).

No claim of a single root cause is justified. A causal attribution would require content, caption-group or source-matched test/validation sets, or an external OOD benchmark, none of which exists in the current artifacts.

---

## 5. Candidate comparison and operating points

| Criterion | MLP-small | MLP-large | XGB-PCA83 |
|---|---:|---:|---:|
| Test ROC-AUC | **0.9616** | 0.9609 | 0.9496 |
| Test PR-AUC | 0.9917 | **0.9919** | 0.9886 |
| Test accuracy | **0.8731** | 0.8488 | 0.8481 |
| Test balanced accuracy | **0.8977** | 0.8902 | 0.8737 |
| Test recall | **0.8608** | 0.8281 | 0.8353 |
| Test FPR | 0.0653 | **0.0476** | 0.0879 |
| Test precision | 0.9850 | **0.9886** | 0.9794 |
| Val→test AUC gap | 0.0293 | 0.0331 | **0.0187** |
| Threshold proximity ±0.02 | **0.96%** | 1.99% | 5.18% |
| Parameter/ensemble size | 9,473 | 70,785 | 300 trees / 16,133 leaves |

**Recommendation for the current decision:** retain **MLP-small** as the leading balanced candidate, with **MLP-large** as the lower-false-positive / higher-PR-AUC alternative. Keep ROC-AUC, PR-AUC, accuracy and balanced accuracy distinct; the preferred operating point depends on error costs. Do not call either a validated winner. The exploratory paired-bootstrap interval for MLP-small vs MLP-large AUC crosses zero, but does not establish equivalence; all three models were compared after the test set had been opened.

---

## 6. Error analysis

### 6.1 Error counts, margins and confidence

| Model | FP (real) | FN (AI) | FPR | FNR | Median FP margin | Median FN margin | High-confidence FP (≥thr+0.10) | High-confidence FN (≤thr−0.10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP-small | 490 | 5,220 | 0.0653 | 0.1392 | +0.143 | 0.448 | 339 | 4,463 |
| MLP-large | 357 | 6,448 | 0.0476 | 0.1719 | +0.062 | 0.520 | 0 | 5,229 |
| XGB-PCA83 | 659 | 6,175 | 0.0879 | 0.1647 | +0.052 | 0.102 | 38 | 3,122 |

The false negatives are not mostly borderline. For both MLPs the median FN lies 0.45–0.52 below the threshold, and thousands are more than 0.10 below it. This is a distribution/feature-representation problem, not merely a threshold-placement problem. XGBoost's false negatives are closer to the boundary (median margin 0.102), consistent with its denser score distribution near the threshold.

### 6.2 Error overlap

| Pair | Errors A | Errors B | Both wrong | Either wrong | Jaccard | Phi (binary errors) | Score Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP-small / MLP-large | 5,710 | 6,805 | 4,816 | 7,699 | 0.626 | 0.737 | 0.948 |
| MLP-small / XGB-PCA83 | 5,710 | 6,834 | 3,115 | 9,429 | 0.330 | 0.418 | 0.822 |
| MLP-large / XGB-PCA83 | 6,805 | 6,834 | 3,108 | 10,531 | 0.295 | 0.359 | 0.789 |

Exact error patterns (MLP-small, MLP-large, XGB-PCA83; 1 = wrong): 000 = 34,102; 100 = 367; 010 = 1,469; 001 = 3,199; 110 = 2,228; 101 = 527; 011 = 520; 111 = 2,588. The all-three error set is 2,588 images (5.75% of test), while 5,674 images are wrong for exactly one model.

The MLP pair is highly redundant. XGB-PCA83 adds the most complementary errors: 2,228 images are correct only for XGB-PCA83, and 2,588 are missed by all three. A diagnostic majority vote reaches BA 0.9003 (FP 404, FN 5,459); mean raw score reaches AUC 0.9684, and mean logit 0.9685. These post-hoc numbers are **not** a validated ensemble and should not be used to select a fusion model without a pre-specified calibration protocol.

### 6.3 Generator error structure

| Model | SD2.1 FN | SDXL FN | SD3 FN | DALL-E3 FN | Midjourney FN |
|---|---:|---:|---:|---:|---:|
| MLP-small | 1,143 | 178 | 623 | 1,390 | 1,886 |
| MLP-large | 1,746 | 366 | 788 | 1,462 | 2,086 |
| XGB-PCA83 | 2,020 | 182 | 659 | 2,397 | 917 |

The error structure is strongly generator-dependent. Aggregating only by class hides the fact that a model can be near-perfect on SDXL (FNR 2.4–4.9%) and still miss 25–32% of Midjourney or DALL-E3 images.

### 6.4 Image metadata associations (descriptive only)

The test scan confirms a strong dataset confound: 100% of AI images are square with fixed native sizes (SD2.1 768×768, SDXL 1024×1024, SD3 1024×1024, DALL-E3 270×270, Midjourney 436×436), while only 2.27% of real images are square (median 640×480). All images are JPEG with `q0_sum=1858` and two quantisation tables, so quantisation-table metadata is constant and cannot explain error variation within this test set.

Real-image false positives are more frequent in the lowest file-size quartile (MLP-small 10.99%, MLP-large 7.41%, XGB-PCA83 11.68%) than in the middle quartiles (3–8%). AI false negatives differ by generator and are therefore confounded with generator identity. These are descriptive associations, not causal evidence that file size or resolution drives the decision. The canonical preprocessing intentionally removes native resolution/aspect ratio, so metadata must not be reintroduced as a shortcut.

---

## 7. Architecture and implementation audit

### 7.1 Verified implementation

- **TinyMLP:** `Linear(input, hidden) → BatchNorm1d → ReLU → Dropout(0.2)` per layer, final single logit. Small hidden `(64, 32)`: 9,473 parameters. Large hidden `(256, 128, 64)`: 70,785 parameters. Train-only feature mean/std buffers standardise the input inside `forward()`.
- **XGBoost:** CPU `hist`, 300 estimators, max depth 6, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, max_bin 256, log-loss, 50-round early stopping. The selected model has 300 trees / 16,133 leaves and `best_iteration=299`.
- **PCA83:** train-only `StandardScaler` + `PCA(83)` fitted on 42,000 training rows; validation/test are transform-only. Phase 7 verified 18/18 PCA fit artifacts and all feature orders.
- **Checkpoint selection:** PyTorch trainer saves on minimum `ae_val` BCE loss with patience 8; tabular trainer calls the same wrapper path with `X_va_es` (3,600 rows). Full validation (9,000) is used for final reporting, not checkpoint selection.
- **Threshold:** balanced accuracy on `threshold_sel` (2,700 rows), frozen before test; decision rule `raw_score >= threshold`.

### 7.2 Weaknesses and reporting defects

1. **No per-epoch validation metrics.** Only loss is logged, so the audit cannot locate the epoch where validation AUC/BA peaked or measure calibration drift during training. This is the largest evidence gap in the training-dynamics analysis.
2. **XGBoost history is semantically wrong.** One pseudo-epoch with `train_loss=NaN` and `best_epoch=0` does not represent the fitted 300-tree model. `best_epoch=0` must not be interpreted as round 0. A future fix should persist the full `evals_result()`, `best_iteration`, and a meaningful round/epoch count.
3. **Early stopping monitors only log-loss.** A model can improve log-loss while its balanced accuracy or calibration at the intended operating point worsens. The Phase 9 evidence cannot rule this out because per-epoch metrics were not recorded.
4. **Threshold selection is a single 2,700-row split.** It is correctly isolated, but it provides no uncertainty estimate for the operating point and no calibration curve. The XGB threshold is the most sensitive of the three.
5. **No calibration layer.** Raw sigmoid/logistic scores are used directly. The score distributions are highly non-uniform and differ by generator; calibration would be a legitimate hypothesis to test, but it has not been tested here.
6. **No generator-disjoint training.** All reported generators were present in training. This project has not demonstrated unseen-generator generalisation, regardless of aggregate test AUC.
7. **Model comparison after opening test.** The test set has now been used for comparative reporting across 75 experiments. Any future selection among these candidates is no longer a clean confirmatory test; a fresh external or held-out generator-disjoint set is required for that claim.

---

## 8. Documentation audit

### 8.1 Discrepancies found

| Document | Stale statement | Verified current state |
|---|---|---|
| `README.md` | 44/44 forensic experiments; 45k test not executed | 75/75 trained; 75/75 test evaluated |
| `PROJECT.md` | 44/44; test evaluation pending; Block 3 partial execution | 75/75 trained; Phase 7 test complete; Phase 8 train audit complete; Phase 9 audit complete |
| `docs/PROJECT_STATUS.md` | 44/44; test pending | 75/75 trained and tested; update pending list |
| `docs/ARCHITECTURE.md` | 44/44; Block 4 not executed | 75/75 trained; 75/75 test evaluated; Phase 9 audit complete |
| `docs/BLOCK_3_MODELS.md` | 44 registered experiments | 75 registered forensic experiments |
| `docs/BLOCK_4_EVALUATION.md` | test evaluation not completed | 75/75 test evaluation complete; Phase 9 comparative audit complete |
| `docs/FORENSIC_PIPELINE.md` | 44/44; final test pending | 75/75; final test complete |

These were status/count discrepancies. The model descriptions in `docs/BLOCK_3_MODELS.md` (hidden widths, dropout, BatchNorm, AdamW, batch size) matched the source and were retained.

### 8.2 Documentation policy applied

- Updated only verified status, counts, links and findings.
- Did not overwrite Phase 6/7/8 reports or any historical output.
- Marked Phase 9 results as audit findings, not validated improvements.
- Kept the distinction between validation-selected thresholds and retrospective test diagnostics explicit.
- Did not convert hypotheses (calibration, generator-disjoint training, more XGB rounds) into claimed improvements.

---

## 9. Recommendations — top five actions before further training

These are hypotheses/next steps, not validated improvements.

1. **Do not launch another architecture or hyperparameter sweep on this test split.** Freeze the current candidate set and create a genuinely independent evaluation: either a new external dataset or a pre-registered generator-disjoint / group-disjoint split. The present test set has been used comparatively and is no longer a clean confirmatory set.
2. **Run a leave-one-generator-out experiment (or a group-aware split).** The current evidence shows generator-specific failure but cannot separate unseen-generator generalisation from same-generator covariate shift. This is the single most important scientific gap.
3. **Add per-epoch validation AUC, balanced accuracy and calibration error to the training history; persist top-k checkpoints and the full XGBoost `evals_result()` + `best_iteration`.** The current loss-only history cannot answer when metric-level overfitting begins or whether early stopping selected the best operating model.
4. **Pre-register the operating point and quantify threshold uncertainty.** Choose FPR/recall budgets before looking at test, estimate threshold variability by resampling the 2,700-row `threshold_sel`, and report calibration/reliability by generator. Do not tune a threshold on test.
5. **Investigate the AI lower-tail and real upper-tail errors with matched controls.** Stratify by generator, content/caption group, file size and source resolution, and consider an external OOD set. The MLP failures are dominated by a low-score AI tail (median FN margin 0.45–0.52), while XGB's failures are dominated by upward-shifted real scores; these require different diagnostics and possibly different features, not simply more epochs.

Secondary actions: correct the XGBoost history writer; document 75/75; keep duplicate and generator-confound limitations visible; avoid treating the diagnostic ensemble as a candidate.

---

## 10. Limitations

- Per-epoch AUC/BA/calibration were not recorded, so overfitting is inferred from losses and endpoint metrics, not from metric trajectories.
- Train loss includes dropout; absolute train/validation loss gaps are not directly comparable. Metric gaps are the stronger evidence.
- The test set is fixed and has now been used for comparative analysis. No confidence interval can restore an untouched confirmatory status.
- `tables/auc_paired_bootstrap.csv` contains an exploratory paired, class-stratified image bootstrap of test ROC-AUC differences (1,000 replicates; same resampled image indices for both models in each replicate; percentile 95% intervals). The column `p_two_sided_approx` is the sign-tail approximation `2 × min(P*(Δ≤0), P*(Δ≥0))`, not a null-centered, calibrated hypothesis-test p-value; `0.000` means no opposing-sign bootstrap replicates at this finite resolution, not literal probability zero. No adjustment was made for the three pairwise comparisons. The resampling unit is the image, not duplicate/near-duplicate groups, so any within-group dependence is ignored. These summaries describe test-sampling uncertainty only and do not account for model-selection or dataset-shift uncertainty. See `statistical_comparison_method.json`.
- Image-metadata associations are confounded with generator and cannot be interpreted causally.
- No unseen-generator, compression-robustness or external-OOD result exists for these three candidates. High aggregate test AUC is not evidence of robust generalisation.

---

## 11. Reproducibility and output manifest

Run from the repository root:

```bash
.venv/bin/python outputs/phase9_training_dynamics_audit_v1/phase9_analyze.py
```

Key outputs:

- `phase9_summary.json` — thresholds, model summary, provenance and caveats.
- `figures/fig_training_curves.png` — recorded loss curves and best checkpoints.
- `figures/fig_score_distributions.png`, `fig_score_boxplots.png`, `fig_threshold_cdf.png` — split/class score distributions.
- `figures/fig_generator_metrics.png`, `fig_error_by_generator.png` — generator-specific AUC/FNR.
- `figures/fig_error_overlap.png`, `fig_error_metadata_quartiles.png`, `fig_xgb_data_fraction.png`.
- `tables/training_history_summary.csv`, `training_curves.csv`, `metrics_by_split.csv`, `score_statistics.csv`, `score_shift.csv`, `threshold_diagnostic.csv`, `per_generator_split_metrics.csv`, `test_error_summary.csv`, `error_overlap_pairwise.csv`, `error_overlap_patterns.csv`, `diagnostic_ensemble.csv`, `auc_paired_bootstrap.csv`, `error_metadata_associations.csv`.
- `statistical_comparison_method.json` — paired-bootstrap statistic, resampling details, p-value caveat, results and limitations.
- `file_manifest.csv` — SHA-256 and size for every Phase 9 artifact except the manifest itself (self-hashing is undefined).

All work is read-only with respect to pre-existing artifacts. No source code, config, checkpoint, threshold, dataset, prediction table or historical report was modified.

---

## 12. Completion statement

Phase 9 completed the training-dynamics review, independent metric reproduction, class/generator score-shift analysis, frozen-threshold diagnosis, full error/complementarity analysis, image-metadata association analysis, architecture/provenance audit and documentation correction. The three leading models are **not equally reliable**: MLP-small is the best balanced candidate, MLP-large is the lower-FP alternative, and XGB-PCA83 is the most validation-to-test stable but weakest at the frozen operating point. None has demonstrated unseen-generator generalisation.
