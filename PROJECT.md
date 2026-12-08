# PROJECT.md

# AI-Generated Image Detection — Research Project

## 1. Project Status

**Current phase:** Block 1 & Block 2 complete (Forensics, RGB, and AE data interface); Block 3 & Block 4 frameworks implemented (`src/experiments/`, `src/training/`, `src/ae/`, `src/fusion/`, `src/evaluation/`); **75/75 Forensics validation experiments completed** and **75/75 evaluated on the complete 45,000-image test split with frozen thresholds** (`outputs/phase7_test_evaluation_v1/`); Phase 8 independently reproduced in-sample train performance, Phase 9 completed the training-dynamics, generalisation and documentation audit ([Phase 9 report](outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md)), and Phase 10 completed a read-only training-history audit of 123 root-qualified runs ([analysis](outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md); [missing-data report](outputs/phase10_training_history_audit_v1/missing_data_report.md)). Phase 10 preserves saved metrics, histories, configurations, and prediction references; Phase 7 results are descriptive only, and 44 flagged historical runs are unreliable for performance comparison. The RGB pipeline was redesigned (DEC-017): active inputs are RGB-only (3ch) and RGB+PiD (6ch, PiD computed after target-resolution resize), the active registry is exactly 11 `rgb_v2_*` configurations plus 5 unchanged AE/hybrid configurations, and Lab is removed from active paths (its cache storage requirements were impractical for the available hardware/storage); implementation and lightweight verification are complete, and **the redesigned RGB matrix completed training on 2026-12-07: 11/11 `rgb_v2_*` experiments finished validation-level training successfully** (sequential, from scratch, deduplicated manifests; per-experiment results under `outputs/experiments/rgb_v2_*`). Historical Mode A completed results and the partial Lab-dependent Mode B checkpoint are preserved and must not be treated as results of the redesigned pipeline; the Mode B run must not be resumed. AE full-scale training, Late Fusion calibration and AE/fusion test evaluations remain pending. RGB train+test evaluation of all 11 models completed 2026-12-08 (`outputs/rgb_v2_final_evaluation_v1/`: 41,969 train + 44,988 test deduplicated samples, frozen `threshold_sel` thresholds). **Phase 1 (independent results audit) and Phase 2 (leakage/shortcut investigation) completed 2026-12-08** (`outputs/rgb_v2_final_evaluation_v1/audit/`, `.../audit/phase2/phase2_leakage_investigation.md`): all metrics independently verified with zero discrepancies; no metadata input leakage; no true source-family crossing; **but original image dimensions alone perfectly classify real vs AI on this dataset (confirmed shortcut)** and PiD models are fragile to Gaussian noise. Per DEC-018 the project now prioritizes generalization beyond Defactify and shortcut-controlled evaluation before further architecture development — see [`docs/GENERALIZATION_ROADMAP.md`](docs/GENERALIZATION_ROADMAP.md).


This document describes the current project state.

It is a living document and must be updated when a finalized project state changes.

---

# 2. Research Objective

Investigate whether carefully selected low-level forensic evidence can provide effective AI-generated image detection while reducing:

- training data requirements
- generator exposure requirements
- feature dimensionality
- model complexity
- inference cost

while retaining useful performance on:

- unseen generators
- compressed images
- relevant image transformations

The project prioritizes experimentally demonstrated generalization rather than performance caused by dataset-specific shortcuts.

**Current direction (DEC-018, 2026-12-08):** develop a detector that generalizes beyond Defactify and does not depend on dataset-specific processing artifacts. Shortcut-controlled evaluation and source-family-disjoint hardening take priority over further architecture development. The prioritized plan (shortcut-controlled evaluation, family-disjoint evaluation, leave-one-generator-out, cross-dataset evaluation, processing-robust training, representation experiments, robustness evaluation) is documented in [`docs/GENERALIZATION_ROADMAP.md`](docs/GENERALIZATION_ROADMAP.md); it is not duplicated here.

---

# 3. Research Question

Can carefully selected low-level forensic evidence provide robust AI-image detection with reduced training data, generator exposure, feature dimensionality, model complexity, and inference cost, while remaining useful on unseen generators and compressed images?

---

# 4. Core Experimental Principles

## 4.1 Image-Based Detection

The detector must operate on the image itself.

The following must not be used as detector features:

- captions
- generator identity
- dataset-specific metadata
- filenames
- file paths
- directory names
- source identifiers
- other information that directly reveals the class or source

Metadata may be retained for dataset auditing, split construction, and evaluation.

---

## 4.2 Leakage Prevention

The project actively investigates and controls:

- train/test contamination
- duplicate images
- content leakage
- metadata leakage
- generator leakage
- resolution leakage
- format leakage
- compression leakage
- preprocessing leakage
- target leakage

A detector must not obtain its performance primarily from an unintended dataset shortcut.

---

## 4.3 Experimental Separation

Every experiment must clearly distinguish:

- training data
- validation data
- test data
- generator identity
- target label
- auxiliary metadata

Information used to construct or analyze an experiment must not automatically become model input.

---

# 5. Dataset

## Primary Dataset

Defactify Image Dataset

Source: `Rajarshi-Roy-research/Defactify_Image_Dataset`

Complete dataset structure established by the project's dataset audit:

- **Total Defactify Dataset:** 96,000 images
  - Train: 42,000 images (7 raw Parquet files × 6,000 rows each)
  - Validation: 9,000 images
  - Test: 45,000 images
- Real: 16,000 images
- AI-generated: 80,000 images
- Five AI generator categories (16,000 images per generator category across all splits):
  - 0: Real
  - 1: Stable Diffusion 2.1
  - 2: Stable Diffusion XL
  - 3: Stable Diffusion 3
  - 4: DALL-E 3
  - 5: Midjourney v6

The raw dataset is stored under:

```text
data/defactify/
```

### Current Processed Status

- **Block 1 Processed Dataset:** Materialized for the **train split** (42,000 images at `data/processed/train/`). Validation (9,000) and test (45,000) are preprocessed identically on demand from `data/defactify/data/` via `SplitImageDataset` / `DefactifyDataset` (DEC-009).
- **Block 2 Forensic Dataset:** Materialized for the **train split** (42,000 rows × 111 canonical forensic features at `data/forensic_dataset/features.parquet`). Validation and test forensic features are extracted and cached on demand under `outputs/feature_cache/`.
- **Block 2 RGB & AE Interfaces:** Operate on the fly directly from Block 1 images (`RGBSplitDataset`, `AEDataset`) with zero duplicate image datasets.

---

# 6. Dataset Labels

The dataset contains:

### Label_A

```text
0 = real
1 = AI-generated
```

This is the binary detection target.

### Label_B

The generator/source category label (0=Real, 1=SD2.1, 2=SDXL, 3=SD3, 4=DALL-E3, 5=Midjourney).

This may be used for:

- auditing
- generator-specific analysis
- evaluation
- constructing generator-disjoint experiments

It must not be supplied to the detector as an input feature.

### Caption

Caption/text information may be retained for:

- dataset analysis
- content-leakage analysis
- split analysis

It must not be supplied to the detector as an input feature.

---

# 7. Raw Data Policy

```text
data/defactify/
```

is treated as immutable raw data.

Do not modify files in this directory.

All preprocessing and derived artifacts must be stored separately.

---

# 8. Current Dataset Audit State

An initial dataset integrity audit and a comprehensive 96,000-image confound audit (`src/analysis/defactify_confound_audit.py`) have been completed.

The audit established the expected split totals, class/source counts, absence of null values in audited fields, successful decoding of sampled images, and a bounded exact-duplicate check.

Key confounders identified and controlled:

## Known issue: native resolution differences
Native image dimensions vary substantially between dataset sources/generator categories (100% of AI images are square; 97.46% of real images are non-square). Controlled via canonical largest centered square crop followed by area-based resizing (`cv2.INTER_AREA` to 256×256) per DEC-008.

**Phase 2 refinement (2026-12-08, FACT):** this control is incomplete. Original dimensions alone still classify the label with 100% accuracy (metadata-side), and class-correlated resampling/crop artifacts remain visible in pixel statistics after preprocessing (hand-crafted feature classifier AUC 0.76). The canonical preprocessing applies different resampling chains to square-native AI images and non-square photos. Classified as strong evidence of dataset shortcut availability (`audit/phase2/phase2_leakage_investigation.md` §3, §5); shortcut-controlled evaluation is planned as roadmap item G1.

## Known issue: caption overlap
Captions are extensively reused across the dataset, including across real and generated images. Captions are strictly excluded from detector inputs.

**Phase 2 refinement (2026-12-08, FACT):** true source families (1 real + 5 generated variants sharing a caption) never cross train/validation/test — verified structurally across all 9,943 (caption, official-split) groups. The cross-split overlap is caption *collision* between unrelated families: 55 caption strings span splits (31 train∩test = 240 train / 930 test rows); cross-split same-caption images showed no near-duplicates under a dHash check (weak detector; residual caution retained).

## Known issue: class imbalance
The binary dataset contains substantially more AI-generated images than real images (5:1 ratio). Accuracy alone is not sufficient as a primary metric; ROC-AUC, PR-AUC, F1, and TPR@FPR must be reported.

---

# 9. Preprocessing

The canonical spatial preprocessing pipeline for all images in Block 1 is finalized (DEC-008, DEC-010):

```text
ORIGINAL IMAGE
    ↓
LARGEST CENTERED SQUARE CROP
    ↓
RESIZE TO 256 × 256 (cv2.INTER_AREA)
    ↓
STANDARDIZED PROCESSED IMAGE (RGB, uint8)
```

- Implemented in `src/data/preprocessing.py`.
- Materialized training data stored under `data/processed/train/` (42,000 samples, 42 part files, `manifest.json`).
- Verified by 23/23 passing tests in `src/data/tests/run_tests.py`.

---

# 10. Forensic Feature Families

The canonical forensic feature pool contains exactly **111 features** across five evidence branches:

| Branch | Subbranch | Domain / Description | Canonical Count |
|---|---|---|---:|
| **A** | `A1_FFT` (4) + `A2_SYNTH` (30) | Global spectral energy ratios & per-channel cross-difference periodicity | 34 |
| **B** | `B_HAAR` | 3-level separable 2D Haar DWT subband statistics (energy, absmean, entropy) | 30 |
| **C_LBP** | `C_LBP` | Rotation-invariant uniform LBP histogram & summary statistics | 16 |
| **D_MFR** | `D_MFR` | 3×3 median filter residual summary statistics | 5 |
| **E** | `E1_DCT` (10) + `E2_RESP` (8) + `E3_PHASE` (4) + `E4_GRID` (4) | 8×8 block DCT, controlled JPEG response (Q95..Q60), phase stability, 8×8 grid | 26 |
| **Total** | | **Canonical Forensic Feature Bank** | **111** |

### Alternative / Ablation Branches (Not in Canonical Pool):
- `C_GLCM`: 24 Haralick texture features.
- `C_LBP_EDGE`: 16 Canny edge-guided LBP features.
- `D_HIGHPASS`: 5 Gaussian high-pass residual features.
- `D_LAPLACIAN`: 5 2nd-order Laplacian residual features.

These alternatives are reserved for later ablation studies and are not part of the production 111-feature dataset.

---

# 11. Feature Analysis & Selection (Branch F)

Branch F implements a train-only feature analysis and selection pipeline (`src/forensics/branch_f/`):

- **Statistical Analysis:** Validity stats, univariate ROC-AUC, mutual information, 111×111 Pearson and Spearman redundancy matrices, branch complementarity summaries, generator stability diagnostics, and symmetric JPEG compression degradation (Q95..Q20).
- **Selection Algorithm:** Train-only Maximum Relevance Minimum Redundancy (mRMR) selector producing deterministic ranked feature lists.
- **Budget Views:** Subsets of 111, 64, 32, 16, and 8 features.
- **Persistent Analysis Artifacts:** 19 verified artifacts stored under `analysis/forensic_feature_analysis/`.

---

# 12. Persistent Forensic Dataset (Block 2 Output)

The persistent canonical forensic dataset is materialized under:

```text
data/forensic_dataset/
├── features.parquet                  (42,000 rows × 111 float32 features + 11 metadata columns, 25.88 MB)
├── dataset_manifest.csv              (42,000 rows identity manifest, 2.04 MB)
├── dataset_metadata.json             (Dataset summary and file index)
├── feature_registry.csv              (Machine-readable feature provenance)
├── feature_registry.json             (Full feature metadata schema)
└── selected/
    ├── features_8.parquet            (42,000 rows × 8 features + 11 metadata cols, 2.87 MB)
    ├── features_16.parquet           (42,000 rows × 16 features + 11 metadata cols, 4.52 MB)
    ├── features_32.parquet           (42,000 rows × 32 features + 11 metadata cols, 7.75 MB)
    ├── features_64.parquet           (42,000 rows × 64 features + 11 metadata cols, 14.69 MB)
    ├── features_111.parquet          (42,000 rows × 111 features + 11 metadata cols, 25.80 MB)
    ├── selected_features_8.json
    ├── selected_features_16.json
    ├── selected_features_32.json
    ├── selected_features_64.json
    └── selected_features_111.json
```

- Total directory size: **84 MB**.
- All 42,000 samples verified: 0 NaN, 0 Inf, strict metadata isolation, deterministic sample indices.
- Reader interface: `ForensicDataset` in `src/forensics/dataset.py` allows downstream consumers to load budgets, branch slices, Pandas DataFrames, or PyTorch Datasets with zero dependency on feature extraction code.

---

# 13. Models (Block 3 — Implemented; Partial Execution)

Block 3 consumes the independent Block 2 outputs/interfaces (`src/forensics/train_run.py`, `src/rgb/train_run.py`, `src/ae/train_run.py`):

## Forensic Models (`src/training/models.py`)
- **Active registry models:** XGBoost, CatBoost, Logistic Regression, and TinyMLP (`small`, `large`). The LightGBM wrapper remains only for historical checkpoint compatibility and has no active registry entries.
- **Status:** **75/75** registered forensic experiments completed (validation results and predictions saved under `outputs/experiments/`), and **75/75** evaluated on the complete 45,000-image test split with frozen validation thresholds (`outputs/phase7_test_evaluation_v1/`). The three leading test models are MLP-small (ROC-AUC 0.9616, balanced accuracy 0.8977), MLP-large (0.9609, 0.8902) and XGB-PCA83 (0.9496, 0.8737); see the [Phase 9 report](outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md).

## RGB Models (`src/training/models.py`)
- **Active RGB Matrix:** exactly 11 registered configurations (all distinct `rgb_v2_*` IDs): RGB-only and RGB+PiD MobileNetV3-Small baselines at 256px/100%; three RGB+PiD backbone variants (MobileNetV3-Large, ShuffleNetV2-Small, ShuffleNetV2-Large); three RGB+PiD resolution variants (128/192/224px; 256px shared baseline); three RGB+PiD training-fraction variants (10%/25%/50%; 100% shared baseline). RGB-only is a true 3-channel model; RGB+PiD is 6-channel (RGB then PiD) with pretrained RGB stem weights preserved and PiD stem weights zero-initialized. PiD is computed after target-resolution resize. Historical Lab inputs/modes are inactive; historical artifacts are preserved. No registered RGB configuration uses Lab.
- **Status:** **11/11 validation training runs completed (2026-12-07)** — all 11 revised configurations trained sequentially from scratch on the deduplicated train/validation manifests (best val ROC-AUC: RGB-only baseline 0.9168; RGB+PiD baselines/backbones 0.9973/0.9995/0.9973/0.9984; resolution variants 0.9918/0.9965/0.9980 at 128/192/224px; fraction variants 0.5502/0.9863/0.9971 at 10/25/50%); thresholds frozen on `threshold_sel` only. RGB train+test evaluation completed 2026-12-08 (`outputs/rgb_v2_final_evaluation_v1/`, deduplicated train 41,969 + test 44,988): best test model `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` (test ROC-AUC 0.9995, balanced accuracy 0.9916, F1 0.9925); RGB-only baseline 0.8416. Documented limitation: 31 caption/source families span the deduplicated train and test manifests (see `integrity_report.md`). Historical Mode A completed results and the partial Mode B checkpoint are preserved untouched in `outputs/rgb_ae_deduplicated_audit_retry0w_20261207_093600/`.

## Dual Autoencoders & Hybrid AE v2 (`src/ae/`)
- **Models:** Independent Real & AI Pixel CAEs (`ConvolutionalAutoencoder`), frozen MobileNetV3 feature extractor (`mobilenet_v3_large` 960-d / `mobilenet_v3_small` 576-d) + Real & AI `FeatureAutoencoder`, and Hybrid AE v2 `FusionClassifier`.
- **Status:** Implemented and unit-tested; full-scale training not yet executed.

## Late Fusion (`src/fusion/`)
- **Design:** Post-hoc decision-level fusion (`equal_weight`, `learned_weighted`, `logistic_stacking`) with `ScoreCalibrator`, operating strictly on `fusion_cal` (2,700 val) and `threshold_sel` (2,700 val) after independent model predictions are available.

---

# 14. Evaluation Metrics (Block 4 — Forensic Test Complete)

Implemented in `src/evaluation/` and `src/*/test_run.py`:
- ROC-AUC, PR-AUC, balanced accuracy, precision, recall, F1, TPR@1%FPR, TPR@5%FPR, FPR(real), FNR(AI).
- Per-generator analysis (`Label_B`: Real, SD2.1, SDXL, SD3, DALL-E3, Midjourney).
- Efficiency: feature count, parameter count, model size, latency, RAM/RSS, CUDA VRAM.
- **Execution:** all **75/75** forensic experiments have full 45,000-image test metrics, per-generator metrics and frozen-threshold provenance (`outputs/phase7_test_evaluation_v1/`). The mean test ROC-AUC across the 75 experiments is 0.8488 (median 0.8824); this mean includes deliberately weak ablations and is not a single-model result. RGB train+test evaluation of the 11 `rgb_v2_*` models is complete (`outputs/rgb_v2_final_evaluation_v1/`, best test model `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` at test ROC-AUC 0.9995); AE and fusion test evaluations remain pending.

---

# 15. Generator Generalization Protocol (Protocol Defined)

Generator-disjoint evaluation (leave-one-generator-out) across the five Defactify AI generators remains a protocol design for measuring unseen-generator generalization (not yet executed in full-scale training).

---

# 16. Compression Robustness Protocol (Implemented; Sweep Pending)

Symmetric JPEG evaluation grid implemented in `src/evaluation/robustness.py`:
```text
Clean, Q95, Q80, Q60, Q40, Q20
```
Full-scale robustness sweeps across trained models remain pending.

---

# 17. Research Pipeline & Next Steps

```text
1. Complete Block 1 & Block 2 (Forensics, RGB, AE data interface) [DONE]
2. Run Forensics validation experiments (75/75)                  [DONE]
3. Evaluate all Forensics experiments on the 45k test split      [DONE]
4. Redesign RGB pipeline to RGB/RGB+PiD (DEC-017) & verify        [DONE]
5. Execute the 11-configuration RGB training matrix               [DONE — 11/11 validation runs, 2026-12-07]
6. Execute full-scale AE / Hybrid AE v2 training                  [PENDING]
7. Run RGB/AE/fusion test evaluations & Late Fusion calibration   [RGB train+test DONE 2026-12-08; AE/fusion pending]
8. Execute Block 4 compression robustness & generator-disjoint    [PENDING]
9. Execute the generalization roadmap (DEC-018)                    [PENDING — docs/GENERALIZATION_ROADMAP.md]
```

---

# 18. Current Completed Work

- Primary dataset selected (`Defactify_Image_Dataset`, 96k total images).
- Raw dataset stored under `data/defactify/`.
- Dataset integrity and 96k-image confound audit completed.
- Canonical spatial preprocessing finalized (DEC-008: largest centered square crop $\to$ 256×256 area-based resizing `cv2.INTER_AREA`).
- Block 1 training dataset materialized at `data/processed/train/` (42,000 images, `manifest.json`).
- Block 1 test suite verified: **23/23 PASS** (`src/data/tests/run_tests.py`).
- Forensic Branch A implemented and verified (34 features: A1 FFT=4, A2 Synthbuster=30).
- Forensic Branch B implemented and verified (30 features: 3-level Haar DWT).
- Forensic Branch C implemented and verified (16 canonical LBP features; GLCM and edge LBP alternatives).
- Forensic Branch D implemented and verified (5 canonical MFR features; Highpass and Laplacian alternatives).
- Forensic Branch E implemented and verified (26 features: E1 DCT=10, E2 Response=8, E3 Phase=4, E4 Grid=4).
- Branch F Feature Analysis & Selection implemented and verified (19 artifacts, mRMR selector, LightGBM validator).
- Block 2 Persistent Forensic Dataset materialized at `data/forensic_dataset/` (42,000 rows × 111 features, 11 metadata columns, 5 persistent selected budget views, registries, manifest).
- `ForensicDataset` reader interface implemented and verified (`src/forensics/dataset.py`).
- Block 2 forensic test suite verified: **89/89 PASS** (`src/forensics/tests/run_tests.py`).
- Block 2 RGB Pipeline finalized to active RGB / RGB+PiD inputs (`src/rgb/`):
  - **Active inputs:** RGB-only (3ch) and RGB+PiD (6ch, RGB followed by PiD residual channels), with PiD (BT.601 YCbCr round-trip, $s=0.2$; DEC-015, unchanged) computed after target-resolution resize.
  - **Optional PiD cache:** train/validation only, lossless Zarr v2, manifest/identity/label/checksum validated, bounded-memory atomic construction, stale/incomplete/corrupt rejection, storage preflight with temporary overhead and 5 GiB free-space reserve.
  - **Historical preservation:** Lab modules, NQP research code, and prior experiment outputs/checkpoints are preserved but excluded from active datasets, runners, registry and cache paths.

- Block 2 AE data interface (`src/ae/dataset.py`, `src/ae/loader.py`) and Dual AE / Hybrid AE v2 pipeline (`src/ae/`) implemented and unit-tested (`src/ae/tests/`).
- Experiment registry (`src/experiments/`), training framework (`src/training/`), late fusion (`src/fusion/`), and Block 4 evaluation framework (`src/evaluation/`) implemented and unit-tested (`tests/`).
- Forensics Block 3 validation runs: **75/75 registered experiments completed** (`outputs/experiments/forensic_*`).
- Forensics Block 4 test evaluation: **75/75 experiments evaluated on the complete 45,000-image test split** with frozen validation thresholds (`outputs/phase7_test_evaluation_v1/`).
- Phase 8 independent train-performance audit: three leading checkpoints reproduced on all 42,000 training rows with zero metric discrepancies.
- Phase 9 training-dynamics/generalisation/documentation audit: complete; see [`PHASE9_REPORT.md`](outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md).
- RGB v2 final train+test evaluation: complete (`outputs/rgb_v2_final_evaluation_v1/`).
- Phase 1 independent results audit: complete (`outputs/rgb_v2_final_evaluation_v1/audit/phase1_complete_results.md`) — all 693 stored metric values independently recomputed with zero discrepancies (max abs diff ≤ 2.2e-16); confusion matrices exactly equal; label/threshold/prediction semantics verified.
- Phase 2 leakage/shortcut investigation: complete (`outputs/rgb_v2_final_evaluation_v1/audit/phase2/phase2_leakage_investigation.md`) — no metadata input leakage (code-level), no true source-family crossing (structural proof), confirmed perfect dimension/aspect shortcut, PiD ablations (zero/permuted/noise ≈ chance), noise fragility of PiD models, preprocessing pixel-artifact diagnostics.

---

# 19. Current Pending Work

1. Address the DataLoader worker row-group memory amplification measured during the 2026-12-07 RGB v2 run (~4.8 GB retained per loader worker vs the ~170 MB design estimate in `src/data/parquet_rows.py`); the matrix completed safely under the runner's documented `num_workers=0` configuration, but `num_workers=2` trips the RAM guard on this host.
2. Execute full-scale AE / Hybrid AE v2 training (`src/ae/train_run.py`).
3. Execute untouched test evaluations for the AE pipeline (`src/ae/test_run.py`) and Late Fusion calibration/testing (`src/fusion/cli.py`, `src/fusion/test_run.py`). Forensic (45,000 official) and RGB (44,988 deduplicated) test evaluations are complete (`outputs/phase7_test_evaluation_v1/`, `outputs/rgb_v2_final_evaluation_v1/`).
4. Execute Block 4 compression robustness sweeps and generator-disjoint/leave-one-generator-out evaluations; no unseen-generator generalisation has yet been demonstrated.
5. Correct the XGBoost training-history writer so it records meaningful rounds, `best_iteration`, `train_loss` and the full `evals_result()` instead of the current one-row pseudo-epoch with `best_epoch=0`.
6. Execute the generalization roadmap (`docs/GENERALIZATION_ROADMAP.md`, DEC-018): shortcut-controlled evaluation (G1, highest priority), source-family-disjoint evaluation (G2), leave-one-generator-out (G3), cross-dataset evaluation (G4), processing-robust training (G5), representation experiments (G6), robustness evaluation (G7). Future experiments use the versioned `outputs/generalization_v1/` storage convention defined in the roadmap.

**Resolved investigation item (2026-12-08):** the cross-split source-family overlap item is resolved by Phase 2 — true source families never cross splits; the residual overlap is caption collision (55 strings, no near-duplicates found by dHash), recorded in PROJECT.md §8 and the Phase 2 report. Residual caution retained pending a stronger near-duplicate check (roadmap G2/G4 notes).



---

# 20. Documentation Rule

This document describes the current verified project state.

Do not mark planned work as completed.

Do not convert hypotheses into facts.

Do not remove failed experiments or discovered problems from project history merely because they were inconvenient.

For historical changes, see `CHANGELOG.md`.

For finalized methodological decisions, see `DECISIONS.md`.

