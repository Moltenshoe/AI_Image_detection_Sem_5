# Forensic Pipeline Retraining Roadmap

> **Status: planning only. No forensic training, inference, evaluation, feature extraction, or implementation change is authorized or performed by this document.** The future phases below are gated proposals, not completed work. Do not start Phase 11 or any later phase until the project owner has finished the independent RGB and autoencoder work and explicitly authorizes forensic work.
>
> **Scope:** forensic feature pipeline and forensic models only. RGB and autoencoder pipelines appear solely as dependencies for the later fusion gate; this document is not a roadmap for either pipeline.
>
> **Evidence snapshot:** repository artifacts and audit reports inspected for this roadmap include Phase 4 through Phase 10 records, with Phase 9/10 audits dated 2026-12-06. Paths below are relative to the verified project root.

## Evidence labels used in this document

- **Verified artifact** — directly present in the cited saved project record; no new metric calculation is implied.
- **Audit-reported** — stated by a prior project audit; retained as a report finding, not independently recomputed here.
- **Research context** — external literature or official documentation; it motivates method choices but is not a project result.
- **Proposal** — future work that has not been run or adopted as a finalized project decision.
- **Open / reconcile** — evidence is inconsistent, incomplete, or unavailable and must be resolved before it is relied on.

---

## 1. Purpose and execution status

This document records what has been established about the forensic pipeline, what remains uncertain, and a safe, ordered plan for future work. Its research objective is to develop an efficient detector that learns useful image-forensic evidence and generalizes beyond the generator families represented in its training data.

The roadmap separates four questions that must not be conflated:

1. **Known-generator detection:** performance on AI families included in training.
2. **Unseen-generator generalization:** performance when an entire generator family is excluded from training and validation.
3. **Transformation robustness:** sensitivity to symmetric compression, resizing, blur, or other controlled image changes.
4. **Content/source generalization:** sensitivity to image semantics, prompt/content groups, acquisition sources, and split-specific distributions.

The existing random-split test scores address only descriptive known-generator performance on the current dataset. They do **not** establish unseen-generator generalization. The existing Phase 7 test set has been used for comparisons across 75 configurations; it is no longer a confirmatory selection set.

## 2. Why forensic retraining is deferred

The owner intends to complete the independent RGB and autoencoder pipelines first. Forensic retraining, including the planned tree-budget extension, is therefore deferred. The roadmap does not authorize an automatic phase transition, a run prompt, or any work on the other pipelines.

Even after those pipelines are complete, future forensic work must begin with validation-integrity and distribution-shift diagnostics. The saved Phase 9 audit found a substantial validation-to-test gap for the MLPs, alongside generator-specific difficulty and score-distribution changes. Increasing model capacity, adjusting thresholds, or running broad hyperparameter sweeps before examining that gap would be premature.

The canonical preprocessing contract is finalized in [DECISIONS.md](../DECISIONS.md): centered square crop, resize to 256×256 with `cv2.INTER_AREA`, RGB `uint8`. The Phase 5 geometry diagnostic suggests sensitivity to crop/resampling traces, but it does not justify changing the canonical pipeline. Any preprocessing change requires a separate, explicitly approved, controlled experiment and must not be mixed silently into model comparisons.

## 3. Current forensic architecture and data contract

### 3.1 Input and features

**Verified project contract:** the forensic detector consumes image-derived features only. Captions, generator names, file paths, filenames, EXIF/container metadata, split labels, and source identifiers may be retained for auditing, grouping, or reporting, but never as detector inputs. `Label_A` is the target (`0 = real`, `1 = AI`); generator identity/`Label_B` is evaluation metadata only.

The canonical forensic bank contains **111 scalar `float32` features** across branches A–E:

| Branch | Evidence family | Features |
|---|---|---:|
| A | Frequency / periodicity | 34 |
| B | Haar wavelet | 30 |
| C_LBP | Local texture | 16 |
| D_MFR | Residual / noise | 5 |
| E | JPEG / compression-aware | 26 |
| **Total** |  | **111** |

The registered feature-budget alternatives are 111, 64, 32, 16, and 8, selected via train-only Branch F mRMR. Branch ablations include A, B, C_LBP, D_MFR, E, AB, ABE, and ABCD. Feature selection, standardization, and PCA must be fitted on the training portion of each future fold only. The exact ordered feature list and schema fingerprint must match across fit, validation, and evaluation.

The canonical implementation and model matrix are described in [docs/FORENSIC_PIPELINE.md](FORENSIC_PIPELINE.md), [docs/EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md), and [docs/SCIENTIFIC_CONTROLS.md](SCIENTIFIC_CONTROLS.md). These documents and [DECISIONS.md](../DECISIONS.md) remain authoritative; this roadmap proposes no change to their finalized contracts.

### 3.2 Current validation partition roles

The 9,000-row official validation split is partitioned into:

- `ae_val` (3,600): current neural/tree checkpoint or early-stopping monitor;
- `fusion_cal` (2,700): reserved for score calibration/fusion fitting;
- `threshold_sel` (2,700): frozen threshold selection, historically using balanced accuracy.

For forensic-only training, retain this separation of roles unless a future group-safe protocol replaces it explicitly. Do not use `threshold_sel` for checkpoint selection, or held-out evaluation labels for thresholds. The full 9,000-row validation metrics are a different population from `threshold_sel_2700` metrics; always label which one is being reported.

## 4. Dataset composition and integrity findings

### 4.1 Population and labels

**Verified project records:** the Defactify dataset contains 96,000 images in 16,000 complete original prompt groups. Each group is associated with a real photograph and generated counterparts from five families: Stable Diffusion 2.1, Stable Diffusion XL, Stable Diffusion 3, DALL-E 3, and Midjourney.

| Official split | Real | AI | Total | Original groups |
|---|---:|---:|---:|---:|
| Train | 7,000 | 35,000 | 42,000 | 7,000 |
| Validation | 1,500 | 7,500 | 9,000 | 1,500 |
| Test | 7,500 | 37,500 | 45,000 | 7,500 |
| **Total** | **16,000** | **80,000** | **96,000** | **16,000** |

The five AI families are balanced within each official split (7,000 / 1,500 / 7,500 per family for train / validation / test). Overall AI prevalence is 83.33%, so the random baseline for average precision on the full population is approximately **0.833**, not 0.5. A paired real-versus-one-generator subset is approximately 50/50 when complete counterpart groups are preserved; report its actual counts and corresponding AP baseline.

### 4.2 Caption reuse and conflicting audit versions

Captions are shared by real and generated counterparts and may repeat across multiple original groups. They are permissible only for leakage-safe grouping and content diagnostics, never as detector input.

- The parseable later summary [`inv_a_duplicates.json`](../outputs/phase4_diagnostics/inv_a_duplicates.json) reports **55 caption strings crossing official splits** and zero cross-split identical-real-byte cases among those caption overlaps.
- The older [`inv_a_structure.json`](../outputs/phase4_diagnostics/inv_a_structure.json) reports 37 crossing captions and 8,913 unique captions. Treat those figures as a superseded/stale version; do not combine them with the later 55-caption result.
- The corrected audit brief supplied for this roadmap reports 9,879 distinct caption strings. That total is **not independently established by the currently parseable duplicate summary**. Resolve the cardinality discrepancy against a complete, versioned source before relying on it.
- The expected `analysis/defactify_confound_audit_summary.md` path is absent in the checked repository. Its absence does not invalidate the available Phase 4 JSON, but it removes a convenient narrative source.

**Open / reconcile:** before any repartitioning, create a reproducible caption crosswalk using stable IDs and one documented string-normalization rule (for example Unicode NFC plus trimming/collapsing whitespace; preserve case and punctuation unless a justified audit rule says otherwise). Retain both raw and normalized strings and group reasons. Never silently infer that similar captions are identical.

### 4.3 Exact duplicates and near-duplicate evidence

The corrected duplicate summary supplied for this roadmap reports **71 rows across 19 exact duplicate groups**, with 12 groups crossing official splits. It reports 54 rows participating in cross-split exact-duplicate groups; all reported exact duplicates are Midjourney. It further reports 9 validation rows duplicated with train, 9 test rows duplicated with train, 4 test rows duplicated with validation, and no exact real-image duplicate crossing splits.

Available corroboration and limitation:

- The parseable [`inv_a_duplicates.json`](../outputs/phase4_diagnostics/inv_a_duplicates.json) confirms 19 groups, 71 rows, and 12 cross-split groups.
- The later [`inv_a_duplicates_v2.json`](../outputs/phase4_diagnostics/inv_a_duplicates_v2.json) begins with the corrected split/generator row counts (9 test, 36 train, 9 validation rows, all Midjourney) but is **truncated/malformed** before its remaining fields and closing structure. Treat split-specific details from it as reported, not a complete machine-readable manifest.
- The Phase 7 pre-evaluation audit independently confirms 12 exact pixel-hash groups crossing splits and **9 test rows** (0.020% of the test set) sharing exact bytes with train/validation. It retained all samples and did not change the official test population ([Phase 7 audit](../outputs/phase7_test_evaluation_v1/audit_report.md)).

The 54 rows refer to all rows participating in cross-split exact-duplicate groups, not 54 additional validation/test cases. The split-specific overlap counts can refer to shared groups where a row is related to more than one split; do not add pairwise counts as if they were disjoint. Phase 11 must resolve exact duplicated IDs and group membership from a complete corrected manifest before producing cleaned diagnostics.

Near-duplicate counts depend on the perceptual-hash/Hamming-distance rule. [`inv_a_near_dup_final.json`](../outputs/phase4_diagnostics/inv_a_near_dup_final.json) uses a different criterion from older Phase 4 summaries. Same-caption images are expected to share semantic content, and perceptual similarity is not proof of identity. Do not automatically merge all dHash-near pairs. Preserve ambiguous candidates and document any manual or threshold-based inclusion rule.

### 4.4 Dataset shortcuts and evidence limits

Phase 4 and Phase 5 reports identify important risks without establishing a single cause:

- In the Phase 4 scan, generated images were square with generator-characteristic native dimensions, while most real images were non-square (about 97.5% per the project audit). Test real images were 2.27% square; generator sizes were highly characteristic. The metadata audit's saved logistic baseline reports ROC-AUC 0.9950, PR-AUC 0.9989, and balanced accuracy 0.9706; the same JSON does not explicitly label the result block's split, so retain it as a **reported metadata-only diagnostic**, not as a verified validation score. The reported pixel-only ROC-AUC is 0.6268.
- The Phase 4 111-feature generator-prediction audit reports 96.0% training accuracy on 42,000 rows. This is evidence of strong generator association in the representation on that training population, not proof of unseen-generator performance or of an illegitimate causal shortcut ([generator prediction](../outputs/phase4_diagnostics/inv_c_generator_prediction.json), [feature associations](../outputs/phase4_diagnostics/inv_c_feature_assoc.json)).
- The Phase 5 validation-only diagnostic compared canonical crop/resize with centered neutral-gray padding on 100 images (50 real, 10 per AI family). The 50 AI images and four square real images were pixel-identical between conditions; only the 46 non-square real images changed. All four evaluated detectors lost ROC-AUC under padding (MLP-small 0.9904→0.9732; XGB-PCA83 0.9784→0.9448; LogReg-PCA83 0.9060→0.7964; partially trained RGB model 0.9152→0.7244). The sample is small and padding adds pixels, so this shows sensitivity to geometry/preprocessing traces, not that crop-based preprocessing is preferable or that geometry alone caused the effect ([Phase 5 report](../outputs/phase5_geometry_diagnostic/report.md)).

**Decision:** keep metadata and captions out of the detector, keep transformations symmetric between classes, retain canonical preprocessing, and treat pixel-derived traces as hypotheses to investigate. The causal contributions of semantic content, geometry/resampling, generator fingerprints, and source distributions remain unresolved.

## 5. Historical experiment reliability

- **Valid active matrix:** 75 completed Phase 6 forensic experiments under [`outputs/forensic_matrix_phase6_v1/`](../outputs/forensic_matrix_phase6_v1/). The test audit independently checked 75/75 checkpoints/configs/feature orders and froze thresholds from `threshold_sel_2700` ([Phase 6 matrix](../outputs/forensic_matrix_phase6_v1/experiment_results.csv), [Phase 7 audit](../outputs/phase7_test_evaluation_v1/audit_report.md)).
- **Historical unreliable set:** 44 runs in [`outputs/experiments/HISTORICAL_UNRELIABLE.json`](../outputs/experiments/HISTORICAL_UNRELIABLE.json) are flagged for a train/validation feature-column ordering mismatch. Preserve their artifacts for history, but exclude their validation AUC/loss, selected hyperparameters, early stopping, checkpoint rankings, and cross-run performance claims.
- **Separate roots:** Phase 10 keeps repeated experiment IDs distinct using artifact-root-qualified run keys. Three `benchmark_phase3` runs are a separate evidence set and must not be merged into Phase 6 merely because IDs repeat. Phase 10 also inventories one interrupted RGB run; it is outside this forensic roadmap.
- The valid Phase 6 active registry includes XGBoost, CatBoost, Logistic Regression, and TinyMLP. LightGBM remains for historical checkpoint compatibility and is not an active registered forensic model. There is no clean Phase 6 LightGBM result to use as evidence.

The Phase 10 audit is read-only and preserves saved history without filling missing values or rescoring predictions ([analysis](../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md), [missing-data report](../outputs/phase10_training_history_audit_v1/missing_data_report.md)).

## 6. Existing model results and candidate decisions

### 6.1 Saved comparison (historical/descriptive)

The following AUCs use **full validation (9,000 rows)** and **Phase 7 test (45,000 rows)**. Test metrics are descriptive historical records only; they must not be used to select a future model. Test values in Phase 7 were scored with frozen Phase 6 thresholds.

| Candidate | Full-validation ROC-AUC | Phase 7 test ROC-AUC | Test accuracy | Test balanced accuracy | Current role |
|---|---:|---:|---:|---:|---|
| MLP-small, full 111 | 0.9909 | 0.9616 | 0.8731 | 0.8977 | Retain as balanced-point candidate; **not a winner** |
| MLP-large, full 111 | 0.9940 | 0.9609 | 0.8488 | 0.8902 | Retain as higher-validation / lower-test-FPR alternative |
| XGBoost, full 111 | 0.9752 | 0.9422 | — | — | Retain for matched comparison; higher saved full-validation AUC than PCA83 |
| XGBoost, PCA83 | 0.9683 | 0.9496 | — | — | Retain as a distinct compact representation; higher saved test AUC is not a selection argument |
| CatBoost, full 111 | 0.9710 | 0.9409 | — | — | Retain as tree-family candidate; iteration budget may be insufficient |

Sources: [Phase 6 experiment matrix](../outputs/forensic_matrix_phase6_v1/experiment_results.csv), [Phase 7 test results](../outputs/phase7_test_evaluation_v1/test_results.csv), and [Phase 8 train/validation/test comparison](../outputs/phase8_train_performance_v1/train_vs_validation_vs_test.csv). Dashes indicate values not quoted in this summary table, not a claim that no saved metric exists.

**Metric-population warning:** the Phase 6 matrix also contains `threshold_sel_2700` metrics, which are not interchangeable with full-validation metrics. For example, MLP-small ROC-AUC is 0.9910 on `threshold_sel_2700` versus 0.9909 on the full validation population. Always identify the subset and denominator.

### 6.2 MLP evidence and interpretation

Phase 8 records train/validation/test ROC-AUC of **0.9961 / 0.9909 / 0.9616** for MLP-small and **0.9990 / 0.9940 / 0.9609** for MLP-large. The MLP-small minus MLP-large test AUC difference is only 0.000697. Phase 9's exploratory paired, class-stratified image bootstrap gave an unadjusted 95% percentile interval of [-0.000236, +0.001567] and approximate sign-tail value 0.156; the interval crossing zero neither establishes a winner nor equivalence. The analysis omitted multiple-comparison adjustment, duplicate-group clustering, and model-selection/dataset-shift uncertainty. It is post-hoc test evidence, not a basis for future selection.

Recorded Phase 6 histories (seed 42):

- **MLP-large:** 37/40 epochs; train loss 0.25364→0.04646; best validation BCE 0.07282 at epoch 28; final 0.07883; early stopping after patience 8. Training loss kept falling after epoch 28 while validation loss rose.
- **MLP-small:** 40/40 epochs; train loss 0.33447→0.08680; best validation BCE 0.08278 at epoch 37; final 0.08762; configured epoch budget reached.

Checkpoint selection monitored BCE on `ae_val` (3,600 rows), not full-validation AUC or balanced accuracy. The selected checkpoint is not the epoch with the best full-validation metric unless separately shown.

**Candidate decision:** keep both architectures as competing candidates. MLP-small was described in Phase 9 as the leading balanced candidate on the opened test split; MLP-large had higher validation AUC, higher test PR-AUC/precision/specificity and lower test FPR. Neither is statistically established as superior. Do not increase capacity absent evidence.

### 6.3 Tree evidence and iteration budgets

- **XGBoost full111:** saved configuration uses 300 estimators, learning rate 0.05, depth 6, subsample 0.8, column subsample 0.8, `hist` CPU tree method, and 50-round early stopping. Validation log-loss was best at round 299; training stopped at the cap. Saved Phase 6 full-validation ROC-AUC is 0.9752, test ROC-AUC 0.9422.
- **XGBoost PCA83:** train-fitted standardization plus PCA(83); 300-round cap; validation log-loss best at round 299; full-validation AUC 0.9683 and descriptive test AUC 0.9496. Do not select PCA83 on its higher test AUC.
- **XGBoost D-MFR exceptions:** the D-MFR full, PCA2, and PCA3 variants stopped at 194, 147, and 203 rounds respectively. It is false that every Phase 6 XGBoost fit reached the cap.
- **XGBoost history limitation:** Phase 10 recovered per-round validation log-loss from checkpoints but no per-round training log-loss for XGBoost. A train-validation divergence has therefore not been established. The generic `training_history.json` row is a wrapper pseudo-epoch, not the 300-round curve. Before any future refit, verify the runner can persist the needed train/validation curves and correct round metadata. If not, stop for a separately reviewed, minimal logging-only change; no implementation change is made by this roadmap.
- **CatBoost full111:** 500/500 iterations; train Logloss about 0.6506→0.1231; validation Logloss about 0.6513→0.1529, with its minimum at the final recorded iteration. Saved validation AUC is about 0.9710 and descriptive test AUC about 0.9409. Reaching the cap suggests the budget may be insufficient to locate an optimum; it does not prove that more trees will improve generalization.

Full per-run histories and the configuration distinctions are in [Phase 10 dynamics](../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md) and [Phase 10 missing-data report](../outputs/phase10_training_history_audit_v1/missing_data_report.md). For XGBoost, use the actual estimator parameter `model_params.learning_rate=0.05`, not a generic optimizer `lr=0.001` field.

### 6.4 Generator-specific discrepancy: Midjourney “accuracy”

The reported “about 0.985 to 0.842 Midjourney accuracy” is **not an apples-to-apples accuracy comparison**:

- Phase 6 `validation_results.json` reports Midjourney `count=1,500`, `accuracy=0.985333`. This is an AI-only subset, so that value is effectively AI recall/TPR at the frozen threshold; it has no validation real negatives in its denominator.
- Phase 7 `per_generator_metrics.csv` reports Midjourney-versus-real `n=15,000` (`7,500` AI + `7,500` real), with paired balanced accuracy/accuracy `0.8416`; its AI recall is `0.748533` and real specificity is `0.934667`.
- On a consistent AI-recall interpretation, the saved comparison is 0.9853 on 1,500 validation Midjourney images versus 0.7485 on 7,500 test Midjourney images. Phase 9 likewise reports the Midjourney validation/test AUC change as 0.9939→0.9265, comparing AI-vs-real ranking metrics.

These are saved descriptive values on different split populations and sample sizes. The 0.9853 and 0.8416 numbers must not be called the same metric or presented as a direct accuracy delta. Phase 11 should compare aligned definitions and denominators from the saved predictions.

## 7. Validation-to-test performance-gap investigation

Phase 9 reports full-validation to test ROC-AUC reductions of 0.0293 for MLP-small, 0.0331 for MLP-large, and 0.0187 for XGB-PCA83. For MLP-small, AI recall falls from 0.9673 to 0.8608 while specificity changes from 0.9413 to 0.9347. Phase 9 attributes the largest observed contribution to class-conditional score shift and generator-specific difficulty, with a smaller threshold effect. This is an audit interpretation, not a causal proof.

The Phase 9 test-label-oracle threshold diagnostic recovered only +0.0016, +0.0068, and +0.0061 balanced accuracy for MLP-small, MLP-large, and XGB-PCA83 respectively. Those retrospective oracle values are not usable thresholds. ROC-AUC is threshold-independent; threshold changes cannot repair an AUC drop.

**Proposal:** the first future investigation should quantify, not assume, the contribution of exact duplicates, score shifts, generator-specific difficulty, geometry/resampling cues, and content/source composition. Keep the canonical preprocessing and historical artifacts unchanged while diagnosing.

## 8. Phase 11 duplicate-cleaned validation protocol

This is a **future, no-training diagnostic phase**. Re-score only saved predictions for validation diagnostics; do not regenerate predictions or overwrite thresholds/results.

1. Recover a complete exact-duplicate manifest with stable sample/image IDs, original-byte and/or canonical pixel hashes, split, generator, and duplicate-group ID. Resolve the truncated `inv_a_duplicates_v2.json` and the reported per-split counts.
2. Join the reported nine validation rows that duplicate train images to saved Phase 6 validation predictions using stable IDs. Identify whether each lies in `ae_val`, `fusion_cal`, or `threshold_sel_2700`.
3. Create a **separate diagnostic** validation view excluding those IDs. Verify the saved Phase 6 `validation_predictions.parquet` includes stable IDs for each affected row; from its existing scores, compute the same validation metrics before and after removal and record denominators. If row-level scores/IDs are unavailable for a run, mark that diagnostic unavailable—do not infer/recreate scores or regenerate predictions. Do not alter the original prediction files, `validation_results.json`, threshold, or Phase 6 matrix.
4. If any duplicate row is in `threshold_sel_2700`, report that contamination explicitly and compute a separately labelled duplicate-clean threshold-selection diagnostic from the remaining permitted validation rows. Do not replace the historical threshold or imply it was selected on the cleaned set.
5. Quantify the actual metric change; nine validation rows are only 0.1% of the 9,000-row population. Do not assume they explain the much larger AUC gap. Audit any other duplicate groups affecting other splits, too.
6. Compare saved validation/test raw-score distributions by class and by Real, SD2.1, SDXL, SD3, DALL-E3, and Midjourney: histograms/quantiles, class-conditional shifts, overlap, false negatives/positives at frozen thresholds, and per-generator ranking. Phase 7 test results remain descriptive, never a selection signal.
7. Compare existing cached canonical feature distributions by split, class, branch, and generator using pre-specified summaries (mean/variance/quantiles and a justified shift statistic such as PSI). Use existing caches only; if a needed feature record is absent, report it missing rather than silently extracting features. Feature-to-shift associations are diagnostic, not causal.
8. Save separate reports/tables under a new phase-specific directory such as `outputs/phase11_forensic_diagnostics_v1/`. Record source hashes, IDs, metric definitions, sample counts, and no-mutation verification.

A validation-vs-test domain classifier is **not part of Phase 11**, which is explicitly no-training. If considered later, it must be a separate, explicitly authorized diagnostic experiment and must not select or tune the detector.

## 9. Leakage-safe grouping and split design

Before any future generator-disjoint fit, build a deterministic graph of samples and use its connected components as `leakage_group_id`:

1. Connect every real image to its generated counterparts from the same original prompt/group.
2. Connect records sharing the same normalized caption string across all official splits.
3. Connect records with byte-exact duplicate hashes and exact canonical-pixel hashes, including matches with unrelated captions.
4. Compute connected components so transitive relationships cannot straddle partitions. All records in a component stay together.
5. Do **not** automatically connect every dHash-near pair. Preserve a separate ambiguity table and justify any later manual inclusion.

The leakage-group manifest must include stable sample ID, official split, label, generator family, original group/prompt ID, raw and normalized caption key, exact byte/pixel hashes where available, `leakage_group_id`, edge/merge reasons, and ambiguity flags. Captions and metadata remain partitioning/audit fields only.

**Proposed data boundary:** build components using all records to detect cross-split links, but exclude from future fold development every component containing any official Phase 7 test record. Use only eligible official train/validation components for future fold train, validation, and internal evaluation; do not train on, tune with, or re-evaluate original test records. Preserve the opened test set as historical/descriptive. Since train/validation records were already used in prior experiment development, new folds remain internal development estimates—not external confirmation.

For each fold, freeze a group-level manifest with train, validation roles (`ae_val`, optional `fusion_cal`, `threshold_sel`), and held-out evaluation IDs **before model training**. Verify with a programmatic integrity report that:

- no `leakage_group_id` crosses train, validation, threshold, or evaluation partitions;
- no original counterpart, exact duplicate, or caption-linked sample crosses a boundary;
- no held-out generator AI or its paired real/related family images are exposed to train or validation for that fold;
- class/generator/group counts and any component imbalance are reported;
- train-only mRMR, scalers, PCA, and all other transforms are fitted only on that fold's training groups;
- feature names/order/fingerprints match exactly through scoring.

Caption reuse may make components large and reduce effective sample size. Before freezing folds, report component-size distribution, classes/families per component, and how many groups/images each fold loses to the held-out component. Do not split a large component merely to reach a target count; revise and document the design instead.

## 10. Five leave-one-generator-out folds

For each fold, the named AI family is excluded from both training and validation. Evaluation uses only the held-out family's AI samples and their associated real images from fully held-out leakage groups. Other AI-family counterparts belonging to those evaluation groups stay out of training and validation.

| Fold | Held-out AI family | Training/validation AI families | Held-out evaluation |
|---|---|---|---|
| 1 | SD 2.1 | SDXL, SD3, DALL-E3, Midjourney | SD 2.1 AI + corresponding real images from held-out groups |
| 2 | SDXL | SD 2.1, SD3, DALL-E3, Midjourney | SDXL AI + corresponding real images from held-out groups |
| 3 | SD3 | SD 2.1, SDXL, DALL-E3, Midjourney | SD3 AI + corresponding real images from held-out groups |
| 4 | DALL-E3 | SD 2.1, SDXL, SD3, Midjourney | DALL-E3 AI + corresponding real images from held-out groups |
| 5 | Midjourney | SD 2.1, SDXL, SD3, DALL-E3 | Midjourney AI + corresponding real images from held-out groups |

Within the remaining families, assign eligible whole leakage components from official train/validation records to train, validation, and internal fold evaluation, then reserve disjoint permitted validation groups for checkpoint selection and threshold selection. No official Phase 7 test record or any component touching it enters a fold. Report each fold's actual counts, not nominal expectations. These are internal development estimates on data already involved in prior project development, not fresh external confirmatory evaluations; an independent final claim requires genuinely new external data or a new generator family.

## 11. Additional Stable Diffusion ecosystem holdout

Run a separate collective-family experiment in addition to the five individual folds:

- **Held-out families:** SD 2.1, SDXL, SD3.
- **Training-side families:** DALL-E3 and Midjourney, with real counterparts from training leakage groups.
- **Evaluation:** held-out SD 2.1, SDXL, and SD3 AI images versus their corresponding real images from fully held-out groups.
- Exclude every other image belonging to an evaluation leakage group from training and validation.

Keep the result separate from individual-family folds. SD 2.1, SDXL, and SD3 belong to the Stable Diffusion ecosystem but are not identical architectures; do not describe them as such. Report per-family metrics and group counts, and bootstrap original leakage groups so the three AI variants paired with one real image are not treated as independent observations.

## 12. XGBoost and CatBoost training-budget extension

This follows Phase 11 and precedes broad hyperparameter/regularization sweeps. It tests **budget sufficiency**, not immediate model selection.

### 12.1 XGBoost

- Retain **full111 and PCA83** as separate candidates. Phase 6 full111 had higher saved full-validation AUC (0.9752 vs 0.9683); PCA83 had higher saved test AUC (0.9496 vs 0.9422). The latter is descriptive only. Compare them on identical clean partitions.
- Hold existing model parameters fixed initially, including actual `learning_rate≈0.05`, and extend maximum rounds to a proposed cap such as 1,500 only after resource preflight. Use the current validated validation role and explicit early stopping.
- Persist per-round training and stopping-validation log-loss, ROC-AUC and PR-AUC; record best and final iteration, patience, chosen checkpoint/hash, elapsed time, and resource use. Do not consume `threshold_sel` during fitting or early stopping.
- Verify the saved checkpoint and prediction path actually use `best_iteration` / the intended `iteration_range`. XGBoost behavior is API/version-sensitive; historical run metadata reports XGBoost 3.4.1, so pin and record the installed version and confirm semantics against its official docs at execution time.

### 12.2 CatBoost

- Retain full111; test a proposed larger iteration cap (for example 1,500) after checking preflight resource limits.
- Use an explicit validation set and overfitting detector; record `eval_metric`, best iteration, stop state, and `use_best_model=True` behavior where appropriate.
- Preserve per-iteration train and validation Logloss, validation AUC/PR-AUC, best/final model and checkpoint hash, duration, and resources. Verify that inference loads the selected best model.

The current CatBoost and XGBoost endpoints do not prove that longer training improves generalization. For the budget test, use the Phase 11 duplicate-clean validation IDs and keep checkpoint-selection, calibration, and threshold-selection roles separate; this removes known exact validation/train overlap but does **not** resolve all caption-linked overlap. Phase 13's connected-component folds remain the generalization gate. Do not begin broad depth/regularization sweeps until these controlled budget tests are complete. Follow [CatBoost overfitting-detector](https://catboost.ai/docs/en/concepts/overfitting-detector) and [best-model parameter](https://catboost.ai/docs/en/references/training-parameters/common) semantics. For XGBoost, review the [Scikit-Learn estimator early-stopping guide](https://xgboost.readthedocs.io/en/latest/python/sklearn_estimator.html) and [Python API](https://xgboost.readthedocs.io/en/latest/python/python_api.html), pinned to the execution environment.

## 13. Multi-seed MLP comparison

After initial grouped diagnostics and the tree-budget check, compare MLP-small and MLP-large on identical leakage-safe folds and identical preprocessing/features/checkpoint rules.

- Run at least **five predetermined seeds** for each architecture; freeze and record the seed list before training. A proposed example is `[42, 123, 2025, 31415, 271828]`; this is a proposal, not a historical run list or finalized project decision.
- Keep the leakage-group manifests and fold membership fixed across seeds. Change model initialization/minibatch order only as intended; do not generate new split membership for every seed.
- Use the current architecture definitions and same checkpoint-selection rule; report best epoch and full histories. Record full validation metrics and thresholds only on permitted validation populations.
- Report each seed, mean, standard deviation, confidence intervals, fold-by-family performance, and failures. Five seeds are a minimum for repeatability, not proof of statistical certainty. Separate variation due to seed, held-out family, and image group.
- The five individual folds × five seeds × two MLP sizes imply at least 50 MLP fits, before the collective holdout. Run sequentially and estimate resources first.

Baseline comparison precedes regularization. Then change one factor at a time: baseline current config (dropout 0.2, weight decay 1e-4), a pre-specified higher weight decay, a slightly stronger dropout, and only then a combined setting if individual results justify it. Freeze exact candidate values before the run; do not increase model capacity without evidence.

## 14. LightGBM benchmark requirements

A clean LightGBM benchmark is optional and should be justified by resource/performance value after the primary candidates. Historical LightGBM runs belong to the unreliable feature-order set; they are not evidence that LightGBM is better or worse.

If benchmarked, use the same leakage-safe fold manifests, 111-feature input (or a separately matched representation), group-safe validation/threshold rules, metrics, seeds where stochastic, and resource accounting as other candidates. Verify ordered feature identity, log complete train/validation histories and best iteration, and save a fresh checkpoint. Do not add LightGBM to the active registry or claim historical superiority without an explicitly reviewed decision.

## 15. Metrics, thresholds, and statistical methodology

### 15.1 Required reporting

For overall and per-generator results, save:

- ROC-AUC;
- Average Precision / PR-AUC, with the exact computation (for example, Average Precision versus trapezoidal PR area), positive prevalence, and baseline stated;
- balanced accuracy, AI recall/TPR, real specificity/TNR, precision, F1, and confusion matrix at the frozen threshold;
- TPR at FPR 1%, 5%, and 10%, calculated from scores and with interpolation/convention documented;
- calibration diagnostics such as Brier score and reliability curve if scores are presented as probabilities;
- per-generator sample counts, per-family metrics, macro-generator mean, worst-family result, and fold-to-fold variation;
- model size/parameters, inference latency, peak RAM/VRAM, and training time.

For individual held-out generator evaluation, report the generator AI images against their paired real counterparts (typically balanced if complete pairs remain). For overall metrics, state actual prevalence; the full dataset's AP random baseline is approximately 0.833, while a balanced paired subset's baseline is approximately 0.5.

### 15.2 Threshold rules

- Threshold-independent metrics (ROC-AUC, AP, fixed-FPR TPR) must be separated from threshold-dependent metrics.
- Select each fold's threshold only using its permitted training-side validation/`threshold_sel` groups and predeclared objective. Record threshold, score direction (`higher = AI`), population, sample IDs/hash, and decision rule (`raw_score >= threshold`).
- Never choose thresholds using held-out generator labels, Phase 7 test labels, or a retrospective test oracle. If targeting a fixed FPR, select that threshold on validation only and freeze it for evaluation.
- Keep threshold-selection records and checkpoint-selection records distinct. Do not use the `threshold_sel` groups to tune model capacity or early stopping.

### 15.3 Group-aware uncertainty and comparisons

Individual rows in a prompt/counterpart/duplicate leakage component are dependent. Use a **group-level paired bootstrap**: sample whole `leakage_group_id` clusters, preserve all paired rows in each sampled group, and use the identical resampled groups for both models. Pre-specify a random seed, number of replicates (proposal: at least 2,000), interval method, and primary comparisons. Report paired differences and confidence intervals for AUC, balanced accuracy, and other primary endpoints.

Report seed-to-seed variation separately from group-bootstrap uncertainty and from variation among only five generator families. A bootstrap over image rows is not a substitute for group resampling. Five generator families are too few to support a precise population-wide interval over all possible generators. Correct or label secondary multiple comparisons as exploratory; do not call small single-seed deltas meaningful.

## 16. Regularization, feature ablation, and controlled robustness experiments

These follow the initial clean generator-disjoint baseline; they are not prerequisites to Phase 11 or permission to change preprocessing.

1. **MLP regularization:** one-factor-at-a-time weight decay, then dropout; combined only after individual effects are understood. Use the same group folds and predetermined seeds.
2. **Tree regularization:** investigate one factor at a time (`max_depth`, `min_child_weight`, `reg_lambda`, `reg_alpha`, `subsample`, `colsample_bytree` for XGBoost; corresponding CatBoost depth/regularization controls). Keep the baseline and fit history available for matched comparisons.
3. **Feature budgets and branch ablations:** compare 111/64/32/16/8 and existing branch combinations only with train-only selection inside each fold. Do not mix folds or re-use full-train mRMR/PCA fits that saw a held-out family.
4. **Symmetric transformations:** after a clean baseline, test JPEG qualities (existing project grid Clean/Q95/Q80/Q60/Q40/Q20), resize and other justified perturbations identically for real and AI. Distinguish compression-as-forensic-evidence (Branch E) from compression robustness. Do not casually change canonical crop/resizing in these experiments.
5. **Content/source shift:** report performance by leakage group/content/source strata when such metadata is available and valid for audit use. Metadata may define diagnostics/splits, never detector input. Any causal claim requires a design that isolates the factor rather than a correlation table.

Keep the experimental matrix staged and bounded. Do not run every combination in one sweep or select based on historical Phase 7 test scores.

## 17. Fusion dependencies

Fusion is last. It is not a forensic-only experiment until independent RGB and autoencoder outputs exist, are evaluated, and can be aligned. Do not assume that error complementarity on the open Phase 7 test set translates into future benefit.

Before any future fusion fit:

1. Obtain independent, group-safe out-of-fold predictions from each pipeline.
2. Align by stable sample IDs and verify exact label/split/group correspondence.
3. Measure score correlation and error overlap on development groups only.
4. Fit calibrators/weights only on permitted training-side calibration or out-of-fold data; freeze the threshold on separate validation groups.
5. Evaluate once on held-out groups that were not used to train base models, calibrators, or threshold.
6. Compare against each base pipeline and report group-bootstrap paired differences.

No RGB/AE training plan is included here; their completion is a dependency only.

## 18. Resource and hardware constraints

The recorded machine profile is Intel i7-12650H, 16 GB system RAM, NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM. Current forensic tree training is CPU-oriented (four threads); the MLP can use modest batches. The roadmap must remain feasible on this hardware:

- Run one experiment at a time; do not schedule model/fold grids concurrently.
- Keep CPU thread counts bounded (four unless preflight supports a justified change); use bounded DataLoader workers and batch sizes.
- Before a long fit, record free disk/RAM/VRAM and run a representative resource pilot. Refuse to start if the configured safety guard fails.
- Use atomic/checkpointed writes and resumable run metadata without overwriting existing experiment IDs.
- Estimate the 1,500-round tree budget and 50-run MLP minimum before launch; reduce optional breadth before relaxing resource guards.
- Record training time, peak process RSS/system RAM, peak VRAM, inference latency, hardware, package versions, and any resource-triggered interruption.

## 19. Required future artifacts and reproducibility

Every future phase must write to a new versioned directory, for example `outputs/phase11_forensic_diagnostics_v1/` through `outputs/phase15_forensic_fusion_v1/`. These are proposed names; create only when that phase is explicitly authorized. Never overwrite Phase 6–10 outputs or reuse their experiment directories.

At minimum, every fitted run must save:

- immutable config with explicit estimator/optimizer params, seed, fold, train fraction, preprocessing and dataset version;
- code revision/hash and Python/library/hardware environment;
- raw-data and ordered sample-manifest identifiers/hashes;
- leakage-group manifest and fold assignment; exact split counts by class and generator;
- feature-schema fingerprint, ordered names, train-only selection/scaler/PCA fit provenance;
- complete per-epoch/per-round train and validation histories, stop reason, best epoch/iteration, final iteration, patience, and monitored metric;
- best and last checkpoint paths, SHA-256 hashes, and explicit inference/best-iteration behavior;
- checkpoint-selection and threshold-selection records with partition IDs/hash, threshold criterion, direction, and frozen decision rule;
- validation and held-out predictions with stable sample IDs and raw scores;
- overall/per-generator metrics, confusion matrices, ROC and precision-recall curve points, calibration artifacts where applicable;
- group-bootstrap replicate summaries, paired model differences, and interval method;
- model size, parameters, latency, train duration, peak RAM/VRAM, and resource log;
- integrity manifest covering all phase outputs and their source references.

For Phase 11 (no fit), save the duplicate-ID manifest, before/after diagnostic metrics, score/feature-shift summaries and plots, thresholds untouched, source hashes, counts, and integrity checks. Missing evidence stays missing; never rescore test predictions or regenerate features silently.

## 20. Phase-by-phase execution order

This sequence begins only after the project owner explicitly returns to forensic work. It does not auto-start.

| Phase | Name | Main work | Gate before next phase |
|---|---|---|---|
| **11** | Validation integrity and distribution diagnostics | Resolve duplicate IDs; re-score duplicate-cleaned saved validation predictions; inspect threshold membership; compare score/feature distributions | Evidence and denominators reconciled; no historical artifact altered; unknown causes documented |
| **12** | XGBoost/CatBoost budget extension | Extend tree budgets with early stopping and complete histories; verify best-checkpoint inference | XGBoost and CatBoost budget behavior recorded; no test-driven selection; resource feasibility confirmed |
| **13** | Leakage-safe generator-disjoint evaluation | Freeze graph-component manifests; run five individual generator folds plus SD ecosystem holdout | No leakage across any partition; fold counts/hashes verified before training; per-family results complete |
| **14** | Multi-seed MLP comparison and controlled regularization | Five predetermined seeds for small/large MLP; then one-factor regularization and staged ablations/robustness | Same folds/protocol; uncertainty separated by seeds/groups/families; no unsupported winner claim |
| **15** | Complementarity and fusion readiness | Wait for independent RGB/AE predictions; analyze OOF alignment/errors; fit only on permitted development groups | Independent predictions aligned; held-out groups remain untouched by base/fusion/threshold fitting |

Phase 11 is the first forensic investigation once authorized. If it reveals a serious integrity problem, stop and document it; do not continue blindly to tree extension. Phase 12's budget test uses a cleaned validation protocol, but does not replace Phase 13's group-safe generalization evaluation. Any choice among models must be based on the predeclared development objective and group-safe evidence, never on Phase 7 test results.

## 21. Completion criteria and decision gates

### Phase 11 gate

- [ ] Complete exact duplicate IDs and split-specific memberships are recovered and reconciled.
- [ ] Caption-count/version conflict is resolved or explicitly remains a blocker for claims that depend on caption counts.
- [ ] All nine reported validation duplicates are joined to saved predictions and validation roles.
- [ ] Original vs duplicate-cleaned validation diagnostics use identical definitions and list exact denominators.
- [ ] Test remains descriptive; historical predictions, metrics, thresholds and checkpoints remain unchanged.
- [ ] Score/feature-shift observations are described as associations, not causes.

### Phase 12 gate

- [ ] XGBoost full111 and PCA83, plus CatBoost full111, use matched permitted train/validation roles.
- [ ] Complete train/validation histories, early stopping, best iteration, best-checkpoint hash and inference range are verified.
- [ ] No broad regularization sweep or test-based model choice occurred.
- [ ] Resource profile is within the declared hardware guards.

### Phase 13 gate

- [ ] Leakage component construction, exact hashes, caption normalization and ambiguous near-duplicate policy are versioned.
- [ ] Five individual generator-held-out folds and the separate SD2.1/SDXL/SD3 holdout are frozen before any fit.
- [ ] Automated integrity checks prove group and counterpart disjointness for train, validation, threshold, and held-out evaluation.
- [ ] All feature selection/PCA/scaling is train-only per fold; saved feature order matches exactly.
- [ ] Per-generator results report actual paired counts, prevalence, uncertainty, and threshold provenance.

### Phase 14 gate

- [ ] At least five predetermined seeds run for each MLP on identical folds.
- [ ] Seed and group uncertainty are distinct; no single small delta is called meaningful without its interval and limitations.
- [ ] Regularization/ablation changes are staged one factor at a time after baseline.

### Phase 15 gate

- [ ] RGB and AE results exist independently; OOF/group-safe prediction tables align by stable IDs.
- [ ] Complementarity is measured on permitted development groups; fusion fit, calibration, threshold and final evaluation groups are disjoint.
- [ ] Fusion is retained only if it adds defensible value over individual candidates on held-out group evidence.

Before a future deployment/generalization claim, seek an external dataset or genuinely new generator family not used in the extensive Phase 7 comparison. Repartitioning Defactify can support group-safe internal development estimates, but cannot restore a never-opened confirmatory test set.

## 22. Risks, unresolved questions, assumptions, and evidence locations

### Open questions and risks

1. **Phase 4 source reconciliation:** `inv_a_duplicates_v2.json` is truncated; older structure JSON gives 37 cross-split captions/8,913 unique captions while the later parseable duplicate summary gives 55 cross-split captions and the supplied corrected brief gives 9,879 unique captions. The precise corrected caption cardinality and full exact-duplicate ID manifest remain open.
2. **Pairwise exact-duplicate counts:** the corrected brief's 9 validation, 9 test-train, and 4 test-validation counts overlap at group level; the Phase 7 audit confirms nine affected test rows total. Recover row-level IDs before calculating cleaned metrics; do not add pairwise counts naively.
3. **No causal explanation of validation-to-test shift:** Phase 9 observes class-conditional score and generator-specific changes but lacks a matched content/source design to attribute them.
4. **Known-generator test only:** all five current AI families were present in training; no unseen-family generalization has yet been demonstrated.
5. **Open test:** Phase 7 evaluated 75 models on the 45,000-image official test. Future choices need group-safe development results and, for an independent final claim, new external data.
6. **Metric schema mismatch:** Phase 6 AI-only per-generator “accuracy” and Phase 7 paired real-vs-AI accuracy have different denominators. Use explicit definitions and counts.
7. **History completeness:** XGBoost train-per-round loss and some per-epoch classification metrics were not saved. Historical missingness must not be backfilled by inference now.
8. **Group-size effect:** exact-caption and counterpart connected components may create large groups and reduce effective independent sample size. Quantify before fold design.
9. **Confound-causality uncertainty:** native geometry, dimensions, source/content and resampling traces associate with labels/generators; the 100-image Phase 5 study does not isolate cause.
10. **Hardware/time:** 1,500-round tree fits, five-family CV, multiple seeds, and ablations can be lengthy on 16 GB RAM/4 GB VRAM. Sequence and bound the experiment matrix.

### Core project evidence

- [Finalized decisions](../DECISIONS.md)
- [Forensic pipeline and active matrix](FORENSIC_PIPELINE.md)
- [Architecture](ARCHITECTURE.md), [experimental protocol](EXPERIMENTAL_PROTOCOL.md), [scientific controls](SCIENTIFIC_CONTROLS.md), [Block 4 evaluation](BLOCK_4_EVALUATION.md)
- Phase 4: [`inv_a_duplicates.json`](../outputs/phase4_diagnostics/inv_a_duplicates.json), [`inv_a_duplicates_v2.json`](../outputs/phase4_diagnostics/inv_a_duplicates_v2.json), [`inv_a_near_dup_final.json`](../outputs/phase4_diagnostics/inv_a_near_dup_final.json), [`inv_a_structure.json`](../outputs/phase4_diagnostics/inv_a_structure.json), [`inv_b_report.json`](../outputs/phase4_diagnostics/inv_b_report.json), [`inv_c_generator_prediction.json`](../outputs/phase4_diagnostics/inv_c_generator_prediction.json), [`inv_c_feature_assoc.json`](../outputs/phase4_diagnostics/inv_c_feature_assoc.json)
- Phase 5: [geometry diagnostic report](../outputs/phase5_geometry_diagnostic/report.md)
- Phases 6–8: [Phase 6 matrix](../outputs/forensic_matrix_phase6_v1/experiment_results.csv), [Phase 7 audit](../outputs/phase7_test_evaluation_v1/audit_report.md), [Phase 7 results](../outputs/phase7_test_evaluation_v1/test_results.csv), [Phase 8 audit](../outputs/phase8_train_performance_v1/audit_report.md)
- Phases 9–10: [Phase 9 report](../outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md), [Phase 10 training dynamics](../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md), [Phase 10 missing data](../outputs/phase10_training_history_audit_v1/missing_data_report.md)

## 23. Research references

These sources provide methodological context, not evidence that this project's exact 111-feature set or proposed folds will succeed.

1. **Wang, S.-Y., Wang, O., Zhang, R., Owens, A., & Efros, A. A. (2020).** “CNN-Generated Images Are Surprisingly Easy to Spot... for Now.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 8695–8704. Cross-generator detection and controlled post-processing augmentation (including blur/JPEG) motivate separate symmetric robustness tests; this paper is not a direct validation of the forensic feature bank. [CVF Open Access](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html).
2. **Zheng, C., Lin, C., Zhao, Z., Wang, H., Guo, X., Liu, S., & Shen, C. (2024).** “Breaking Semantic Artifacts for Generalized AI-generated Image Detection.” *Advances in Neural Information Processing Systems 37 (NeurIPS 2024).* The paper studies cross-scene generalization and semantic-artifact reliance; it motivates content-aware diagnostics but does not prescribe a proven change to this project's hand-crafted detector. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6dddcff5b115b40c998a08fbd1cea4d7-Abstract.html).
3. **Hasan, M. S., Seum, M., Mursalin, M., Hossain, S., Ahmed, T., Mahmud, R., & Tasnim, S. A. (2026).** “A systematic literature review of cross generator generalization and physical consistency cues in AI generated image and deepfake detection.” *Discover Artificial Intelligence, 6*, Article 1955. It reviews 65 primary studies. Its own limitations include heterogeneous datasets/metrics and no quantitative meta-analysis; the review also did not search Scopus or Web of Science, and no preregistered protocol is reported. Use as qualitative context, not definitive quantitative proof. [Springer article / DOI](https://doi.org/10.1007/s44163-026-02820-w).
4. **Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021).** “Revisiting Deep Learning Models for Tabular Data.” *Advances in Neural Information Processing Systems 34 (NeurIPS 2021).* Relevant as a comparative study of neural and gradient-boosted models on tabular data; model-family performance is dataset-dependent and must be established empirically for these forensic features. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html).
5. **scikit-learn developers.** “Cross-validation: evaluating estimator performance — grouped data / GroupKFold.” Grouped splitters keep a group out of paired training/testing folds; the project must supply its domain-specific connected-component `groups` and generator holdouts. [Official documentation](https://scikit-learn.org/stable/modules/cross_validation.html).
6. **CatBoost documentation.** “Overfitting detector” and “Common parameters (`use_best_model`).” Use the installed-version API to verify stopping and best-model behavior with an explicit validation set. [Overfitting detector](https://catboost.ai/docs/en/concepts/overfitting-detector); [common parameters](https://catboost.ai/docs/en/references/training-parameters/common).
7. **XGBoost documentation.** “Using the Scikit-Learn Estimator Interface” and “Python API Reference.” Early stopping, `best_iteration`, `iteration_range`, and prediction behavior must be checked against the exact pinned XGBoost version used for each run. Historical Phase 6 metadata reports version 3.4.1. [Estimator guide](https://xgboost.readthedocs.io/en/latest/python/sklearn_estimator.html); [Python API](https://xgboost.readthedocs.io/en/latest/python/python_api.html).

---

**Execution boundary:** this roadmap is a plan only. It does not change finalized decisions, select a model, initiate Phase 11, authorize training, or modify the RGB/AE pipelines. The owner must review and explicitly authorize each future phase.
