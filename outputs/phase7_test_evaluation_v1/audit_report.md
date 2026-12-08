# Phase 7 — Pre-Evaluation Audit Report

**Task:** final test evaluation of all 75 Phase 6 forensic experiments on the untouched Defactify test split.
**Date:** 2026-12-06
**Phase 6 source:** `outputs/forensic_matrix_phase6_v1/`
**Phase 7 destination:** `outputs/phase7_test_evaluation_v1/`
**Verdict:** **PASS** — all required artifacts are present, compatible, and traceable. No blocker was found.

## 1. Experiment inventory

| Check | Result |
|---|---|
| Forensic configs in registry | 75 |
| Forensic experiment directories in Phase 6 root | 75 |
| Directory IDs exactly equal registry IDs | PASS (no missing, no extras) |
| Best checkpoint present per experiment | 75/75 |
| `config.json` present and loadable | 75/75 |
| Checkpoints loadable (`torch.load`, weights_only=False) | 75/75 |
| Checkpoint compatibility key equals config key | 75/75 |
| Checkpoint `extra_metadata.feature_names` equals `selected_features.json` order | 75/75 |

The Phase 6 run summary reports `completed=75, failed=0, skipped=0, interrupted=0`; this audit independently confirms the directory population and ID set.

## 2. Feature and preprocessing contract

- The audit called `verify_canonical_preprocessing()`: **PASS**.
- Every experiment’s checkpoint stores the ordered `feature_names` used at fit time. These were compared element-by-element with `selected_features.json`; **0 ordering or membership mismatches**.
- Feature extraction for test uses the same `ForensicPipeline`, 256×256 canonical preprocessing, and the same ordered names as training/validation. No feature selection or scaling was refit.
- The 18 PCA configurations use train-fitted `fit_<key>.pkl`/`.json` artifacts from `outputs/feature_cache/`. Every fit records `fit_split=train`, `fit_num_samples=42000`, `train_fraction=1.0`, `deterministic=true`; the embedded `spec` is byte-equivalent to the checkpoint’s `pca_transform.spec`. **18/18 passed.**
- No test feature cache existed before this phase. A new isolated cache was created at `outputs/phase7_test_evaluation_v1/feature_cache/`; the 36 existing train-fitted PCA files were copied read-only. No Phase 6 cache was modified.

## 3. Frozen threshold provenance

For each of the 75 experiments:

| Check | Result |
|---|---|
| `validation_results.json` present | 75/75 |
| `threshold_selection.partition == "threshold_sel_2700"` | 75/75 |
| Threshold sample IDs equal the canonical fusion `threshold_sel` set (`get_fusion_validation_partitions(seed=42)`) | 75/75 |
| Partition size | 2,700 in every case |
| `frozen_threshold` reproduces `select_threshold_on_validation` on those 2,700 rows | 75/75, max abs diff < 1e-12 |
| Threshold selection criterion | balanced accuracy |

Thresholds are read from the Phase 6 validation artifacts before inference and are applied unchanged. The test runner has no threshold-selection path for `split="test"`; `select_threshold_on_validation` raises on any non-validation split.

## 4. Test population and label isolation

| Property | Value |
|---|---|
| Loader length (`SplitImageDataset(split="test", resolution=256)`) | **45,000** |
| Raw Parquet row count (8 shards) | 45,000 |
| Real (`label_a=0`) | 7,500 |
| AI (`label_a=1`) | 37,500 |
| Real / SD2.1 / SDXL / SD3 / DALL-E3 / Midjourney | 7,500 each |
| Test image IDs | `test_000000` … `test_044999`, unique by construction |

**Inference isolation.** `ModelEvaluator._predict_split` builds features from pixels, calls `model.predict_proba(X)` (or the MLP forward pass), and attaches `label_a`/metadata to the resulting score table only after scoring. Labels are not inputs to the model, feature extraction, threshold lookup, or calibration. All metric computation happens after predictions are frozen to disk.

## 5. Duplicate-image audit

Previously identified duplicate structure was re-used rather than silently redefined:

| Finding | Count | Impact on this evaluation |
|---|---:|---|
| Exact pixel-hash duplicate groups crossing splits | 12 | 9 test rows (0.020%) share exact bytes with train/validation |
| 256-bit dHash duplicate groups crossing splits | 12 | 10 test rows (0.022%) |
| Near-duplicate pairs (Hamming 1–4) crossing splits | 1 | one test–train pair |
| Near-duplicate pairs within test | 6,410 | effective test diversity slightly below 45,000; population retained |
| Exact-duplicate image IDs inside test | 0 | none |
| Identical real-image bytes across splits | 0 per prior caption audit | none |

**Decision:** no sample was removed, relabeled, or reordered. The test population remains exactly 45,000. The overlap is ~0.02% and cannot materially move aggregate metrics; it is documented as a limitation and may slightly inflate test performance for memorizing models. Generator/caption overlap is a dataset property, not a preprocessing choice.

## 6. Test inference controls

- Device: CPU; `configure_cpu_threads(4)` enforced.
- Checkpoint: `checkpoints/best_checkpoint.pt` only; no last-checkpoint fallback, no re-training, no fine-tuning.
- Transformations: train-fitted PCA/scaler objects loaded from Phase 7’s copied fit artifacts; test is transform-only.
- Threshold: frozen Phase 6 value, applied with `raw_score >= threshold` (same rule as validation metrics).
- Output isolation: all predictions/metrics go under `outputs/phase7_test_evaluation_v1/`; Phase 6 checkpoints, predictions, metrics, and caches are read-only.
- Evaluation order: one experiment at a time (sequential); each experiment’s predictions and metrics are flushed before the next starts.

## 7. Residual risks / notes

1. Full-validation comparison (9,000 rows) includes the `ae_val` early-stopping partition for TinyMLP, so validation metrics can be marginally optimistic relative to test. The Phase 6 `threshold_sel` (2,700-row) metrics are reported alongside for a fitting-untouched comparison.
2. PCA configurations inherit the Phase 6 train-only fit; no test refit occurs. The test transform cache is new and isolated.
3. Test metrics are for final comparative reporting only. They are not used to select a model, threshold, or feature set.

## 8. Verdict

All mandatory Stage 1 conditions are satisfied. Proceeding to sequential test inference for all 75 experiments is authorized.
