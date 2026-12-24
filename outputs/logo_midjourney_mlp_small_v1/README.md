# LOGO (Midjourney held out) — TinyMLP-Small, clean re-run

Scope: everything here is newly written. **No existing repo file, checkpoint or cache was modified.**
A repo-level data problem (below) made the originally requested split unusable; the benchmark now runs on
the verified 42,000-row training parquet, and the val/test features are rebuilt from raw images into this folder.

## Timeline / why there are two sets of numbers

| Stage | Artifact | Status |
|---|---|---|
| Run 1 (shared caches, phase 6 protocol) | `../logo_midjourney_mlp_small_v1_invalidated_run_1/` | **INVALID** — log shows `KeyError 'roc_auc_full_validation'` at metadata assembly; its `validation_results.json` / `test_metrics.json` were **not** produced by that script version and its checkpoint does not reproduce its metrics. Do not use. |
| Run 2 (deterministic arms, shared caches) | `logo_midjourney/`, `control_all5/` (overwritten in place by Run 3) | **INVALID** — validation cache content is misaligned with training features (see below); every arm was chance level. |
| **Run 3 (this README)** | `logo_midjourney/`, `control_all5/`, `clean_cache/`, `comparison_logo_vs_control.*` | Valid; verified as described below. Part 1 (Step 1) is the **primary leak-free benchmark**. |

Local decision log (incl. the temporary, byte-identical restore of a pre-existing cache file): `DECISIONS.md`.

## Data problems found and how they were resolved

1. **Misaligned shared validation/test caches.** `outputs/feature_cache/forensic_validation_r256_all111.npz`
   and `outputs/phase7_test_evaluation_v1/feature_cache/forensic_test_r256_all111.npz` do not correspond to the
   images: per-column correlation with the training matrix ≈ 0, nearest-neighbour distance ~5,100 for all 9,000
   rows, zero resolvable row matches, and training a logistic regression on them gives AUC 0.499.
   Verified healthy instead: the 42,000-row training parquet — the historical checkpoint scores AUC
   0.996 on its own rows there. WARNING (unresolved): that test `.npz` is byte-identical to the validation `.npz`.
2. **The train-parquet `image_id` encoding is not split-specific.** Training parquet row *k* is also
   `train_0000k` in the test cache, so the "validation"/"test" images appear to be the same images as the training
   rows. **RESOLUTION:** `test_clean_all111.npz` and `validation_clean_all111.npz` are therefore built from the official
   raw Defactify validation/test splits through the same extraction path as the training parquet.
3. **Leakage now documented, not hidden.** `SplitImageDataset` builds val/test ids as `validation_00k`/`test_00k`
   from the raw files, so they do not collide with `train_…` — but underneath, ~97 % per-row correlation with
   training rows indicates shared/similar source images. That is a property of the Defactify source mix; it is
   reported, not filtered. The only exact duplicates are 9 Real rows (identical constant vectors, benign).
   The 42k training matrix contains 15 exact duplicate Midjourney groups (46 rows, max 5/group) — an intrinsic
   property of the Midjourney source images.

## Step 1 — clean LOGO benchmark on the verified parquet (`logo_bench.py`)

**This is the primary leak-free benchmark.** It is the hash-disjoint 8,400-row generator-stratified hold-out:
its rows are checked disjoint from internal train (overlap 0, identity hashes recorded in
`<arm>/split_definition.json`), and both arms share exactly the same hold-out rows.

- Source: `data/forensic_dataset/features.parquet` (42,000 rows, 111 raw features, no scaling).
- Split (seed 42, `train_test_split(stratify=generator_name)`): **internal train 80 % (33,600)** /
  **internal hold-out 20 % (8,400 = 1,400 per generator)**. Full row positions + identity hashes:
  `<arm>/split_definition.json` (`row_positions_sha256`).
- Per arm, the hold-out is split again into internal-val (70 %) and a stratified 30 % **threshold slice**
  (seed 43); the threshold is frozen on that slice only (`frozen_threshold.json`).
- LOGO arm: all Midjourney rows removed from internal train (28,000 = 5,600 × 5) and from the threshold slice.
  Control arm: all six groups kept (33,600 train; 2,520-row threshold slice).
- `StandardScaler`-equivalent stats fit strictly on the filtered internal train (`scaler.json`); TinyMLP-Small
  (`[64,32]`, dropout 0.2), AdamW, identical hyper-parameters to the phase-6 config; deterministic PyTorch,
  grad-clip 1.0; early stopping on internal val loss.
- Every reported number is computed from the **checkpoint reloaded from disk** (`run/checkpoints/best_checkpoint.pt`),
  `model.eval()` before scoring (`logo_arm.bn_mode_audit` explains why the repo trainer's val path differs).

### RESULT — internal hold-out (frozen threshold)

| Metric | LOGO (Midjourney held out) | Control (all 5) |
|---|---|---|
| Frozen threshold | 0.7749 | 0.8149 |
| Overall ROC-AUC | 0.9059 | 0.9651 |
| Balanced Accuracy | 0.8391 | 0.9045 |
| Accuracy | 0.7743 | 0.8891 |
| LogLoss | 0.5873 | 0.2067 |
| Real specificity | 0.9364 | 0.9277 |
| **Midjourney recall (unseen)** | **0.0839** | (seen) 0.7925 |
| **Midjourney ROC-AUC vs Real (unseen)** | **0.6286** | (seen) 0.9390 |
| Seen-generator mean ROC-AUC | 0.9752 | 0.9651 |
| Seen-generator min ROC-AUC | 0.9580 | 0.9390 |
| Seen-generator recalls (SD2.1 / SDXL / SD3 / DALL-E3) | 0.836 / 0.988 / 0.932 / 0.870 | 0.850 / 0.989 / 0.933 / 0.843 |
| Per-generator ROC-AUC (SD2.1 / SDXL / SD3 / DALL-E3) | 0.962 / 0.996 / 0.986 / 0.958 | 0.959 / 0.994 / 0.982 / 0.951 |

Training was healthy in both arms (40 epochs, best epoch 37 / 36, val loss 0.086 / 0.090).
**The Midjourney-detection drop is the LOGO effect**, not a training failure.

## Step 2 — clean validation/test features from raw images (`logo_clean_cache.py`)

> **Not leak-free — replication, not the primary benchmark.** The raw Defactify validation/test folders overlap
> with the training source images (≈ 97 % per-row correspondence), so these "test" images are largely the same
> images the model trained on. Step 2 exists to prove the extraction path and to re-score the frozen
> checkpoints on raw-image features; **Step 1 is the primary benchmark.**

- Extraction function: `src.forensics.pipeline.ForensicPipeline` over all branches on the canonical 256×256
  uint8 RGB image / 255.0, i.e. the exact code in `src/forensics/dataset_materializer.py` that produced the
  training parquet (HEAD of `dataset_materializer.py` pinned by tag "block 2 dataset 1 is generated", commit
  e0a08a7c). Repo working tree is clean for `src/`.
- VERIFIED on 20 training images: re-extracted features are **bit-identical** (‖X − parquet‖ = 0 for all 20).
- `clean_cache/validation_clean_all111.npz` (9,000 rows, 1,500 per generator, 207 s): the historical checkpoint
  scores **AUC 0.9909**, exactly its stored full-validation value (0.9909) — independent confirmation.
- `clean_cache/test_clean_all111.npz` (45,000 rows, 7,500 per generator, 1,050 s, all finite).
- Scored both frozen checkpoints on the clean test set with the internal-hold-out thresholds (no re-tuning,
  no test-set threshold selection).

### RESULT — raw-image test split (frozen threshold, clean cache)

| Metric | LOGO | Control |
|---|---|---|
| Overall ROC-AUC | 0.9059 | 0.9651 |
| Balanced Accuracy | 0.8391 | 0.9045 |
| Accuracy | 0.7743 | 0.8891 |
| Real specificity | 0.9364 | 0.9277 |
| Midjourney recall / AUC | 0.0839 / 0.6286 | 0.7925 / 0.9390 |

Identical to the internal hold-out row-for-row — expected under overlap finding 3 (test images are the same
*images* as the training rows), so the clean test set measures the same task, not a new one. Reported as measured.
Because of that overlap, **Part 1 (the hash-disjoint 8,400-row stratified hold-out) is the primary leak-free
benchmark**; Part 2 is corroborating evidence and must not be read as an independent generalisation test.

## Reproduce

```bash
.venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_bench.py --arm logo
.venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_bench.py --arm control
.venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_bench.py --compare
.venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_clean_cache.py --split validation   # resumable
.venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_clean_cache.py --split test
.venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_bench.py --arm logo --rescore      # clean test
.venv/bin/python outputs/logo_midjourney_mlp_small_v1/logo_bench.py --arm control --rescore
```

Determinism: two runs of `train_model()` with the same seed give identical epochs, weights and predictions
(the seed is re-applied immediately before model construction).

## Files

`logo_common.py` (data, seeding, training, scoring, threshold), `logo_splits.py` (80/20 stratified split),
`logo_bench.py` (arms + comparison), `logo_arm.py` (test scoring, inspect functions), `logo_clean_cache.py`
(raw-image cache builder), `logo_midjourney_mlp_small.py` (run-1 runner, superseded).

Per arm (`logo_midjourney/`, `control_all5/`): `split_definition.json`, `scaler.json`, `train_summary.json`,
`run/` (config, history, checkpoints), `benchmark_validation.json`, `holdout_predictions.parquet`,
`frozen_threshold.json`, `test_metrics.json`, `test_metrics_benchmark_holdout.json`, `test_predictions.parquet`,
`per_generator_metrics.csv`, `experiment_metadata.json`.
