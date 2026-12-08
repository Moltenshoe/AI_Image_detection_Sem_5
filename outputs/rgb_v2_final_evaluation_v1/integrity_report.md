# RGB v2 Final Evaluation — Data-Integrity & Prediction-Integrity Report

## A. Data-integrity checks (task section 7)

1. **Manifest paths used for inference (FACT):**
   - train: `/home/moltenshoe/Desktop/ArchFiles/UBUNTU_FILES/projects/Minor/outputs/data_integrity/deduplicated_split_v1/train_retained.parquet` (41,969 rows)
   - test: `/home/moltenshoe/Desktop/ArchFiles/UBUNTU_FILES/projects/Minor/outputs/data_integrity/deduplicated_split_v1/test_retained.parquet` (44,988 rows)
   - manifest dir: `/home/moltenshoe/Desktop/ArchFiles/UBUNTU_FILES/projects/Minor/outputs/data_integrity/deduplicated_split_v1` (SHA-256 checksums of every manifest artifact verified against `integrity_report.json` before inference)
2. **Train/test sample-ID overlap (FACT):** 0 overlapping `image_id` values. `sample_idx` is split-local by design and overlaps numerically across splits; `image_id` is the stable global identity and does not overlap.
3. **Labels vs original dataset (FACT):** 86,957 manifest rows compared against the immutable raw Parquet `Label_A`/`Label_B`: 0 mismatches. Every prediction row was additionally checked against the manifest labels/IDs at write time (one-to-one merge validation).
4. **Exactly-once evaluation (FACT):** every retained train and test sample was evaluated exactly once per model; duplicate `sample_idx`/`image_id` counts are zero everywhere (`prediction_integrity.json`, `verification.json`).
5. **Source-image family overlap between train and test (FACT — limitation):**
   - Family definition: exact Caption string from the original dataset metadata (Image.path is a non-informative row-index name; captions are the available original grouping metadata; duplicate_group_id covers exact-hash families)
   - Exact-hash families: 0 shared hashes between retained train and test (original bytes / decoded RGB / canonical 256), 0 duplicate groups spanning splits among retained rows.
   - Caption/source families: 31 families shared between train and test, covering 240 train rows (0.57% of train) and 930 test rows (2.07% of test).
   - Interpretation: Exact-duplicate removal does NOT separate source-image families: captions (source/prompt families) are shared across the deduplicated train and test manifests. Train/test results are therefore NOT proof of source-family-independent generalization.
   - The manifests were NOT modified; the overlap is documented here and in `integrity_context.json`. Results for models can be read alongside this caveat: a small, identically distributed family slice exists on both sides.
6. **Prediction/label alignment (FACT):** verified per model and split at write time (manifest join, one-to-one, on `sample_idx` with exact `image_id`/`label_a`/`label_b`/`generator_name` equality) and re-verified from the stored Parquet in `prediction_integrity.json`.
7. **No test information in training/selection (ATTESTATION + FACT):** thresholds come from the `threshold_sel` validation partition recorded during training; training used train+validation only; the test split was first read during this evaluation phase.

## B. Prediction integrity (task part D)

- Status: **ok**
- Expected counts (from manifests): train 41,969, test 44,988
- Per-model detail: `prediction_integrity.json` (expected vs actual rows, missing IDs, duplicate IDs, label mismatches, alignment flag, non-finite scores, threshold-column consistency).

## C. Deviations

- `pr_auc` follows the forensic definition (Average Precision). Trapezoidal PR-AUC is stored separately as `pr_auc_trapezoidal` and labelled explicitly.
- Group-aware bootstrap confidence intervals are supplementary (the forensic evaluation has no bootstrap component): percentile bootstrap resampling whole caption families, 200 replicates, seed 42.
- Inference used `torch.inference_mode()` (RGB evaluator path) and `num_workers=0`.
