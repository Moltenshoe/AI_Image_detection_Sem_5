# PROJECT.md

# AI-Generated Image Detection — Research Project

## 1. Project Status

**Current phase:** Block 1 & Block 2 complete (Forensics, RGB on-the-fly, and AE data interface); Block 3 & Block 4 frameworks implemented (`src/experiments/`, `src/training/`, `src/ae/`, `src/fusion/`, `src/evaluation/`); **44/44 Forensics validation experiments completed** (`outputs/experiments/`); RGB full-scale training interrupted on first run (`rgb_mobilenet_v3_small_mode_A_r256_f100`); AE full-scale training, Late Fusion calibration, and 45,000-image Test evaluations remain pending.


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

## Known issue: caption overlap
Captions are extensively reused across the dataset, including across real and generated images. Captions are strictly excluded from detector inputs.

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
- **Models:** LightGBM (`small`, `large`), XGBoost, CatBoost, Logistic Regression, TinyMLP (`small`, `large`).
- **Status:** **44/44** registered forensic experiments completed (validation results and predictions saved under `outputs/experiments/`).

## RGB Models (`src/training/models.py`)
- **Active RGB Matrix:** MobileNetV3-Small, ShuffleNetV2 (`small` = `x0_5`, `large` = `x1_5`) across Modes A–D (`3/6/6/9` channels), resolutions `{128, 192, 224, 256}`, and fractions `{0.1, 0.25, 0.5, 1.0}`. (`MobileNetV3-Large` removed per DEC-016; `src/experiments/registry.py` still contains 1 deprecated entry.)
- **Status:** **Not completed** — first full-scale run (`rgb_mobilenet_v3_small_mode_A_r256_f100`) was interrupted during execution.

## Dual Autoencoders & Hybrid AE v2 (`src/ae/`)
- **Models:** Independent Real & AI Pixel CAEs (`ConvolutionalAutoencoder`), frozen MobileNetV3 feature extractor (`mobilenet_v3_large` 960-d / `mobilenet_v3_small` 576-d) + Real & AI `FeatureAutoencoder`, and Hybrid AE v2 `FusionClassifier`.
- **Status:** Implemented and unit-tested; full-scale training not yet executed.

## Late Fusion (`src/fusion/`)
- **Design:** Post-hoc decision-level fusion (`equal_weight`, `learned_weighted`, `logistic_stacking`) with `ScoreCalibrator`, operating strictly on `fusion_cal` (2,700 val) and `threshold_sel` (2,700 val) after independent model predictions are available.

---

# 14. Evaluation Metrics (Block 4 — Implemented; Full Test Pending)

Implemented in `src/evaluation/` and `src/*/test_run.py`:
- ROC-AUC, PR-AUC, balanced accuracy, precision, recall, F1, TPR@1%FPR, TPR@5%FPR, FPR(real), FNR(AI).
- Per-generator analysis (`Label_B`: Real, SD2.1, SDXL, SD3, DALL-E3, Midjourney).
- Efficiency: feature count, parameter count, model size, latency, RAM/RSS, CUDA VRAM.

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
2. Run Forensics validation experiments (44/44)                  [DONE]
3. Audit/optimize training runtime & complete RGB CNN training    [PENDING]
4. Execute full-scale AE / Hybrid AE v2 training                  [PENDING]
5. Run untouched 45,000-image test evaluations & Late Fusion      [PENDING]
6. Execute Block 4 compression robustness & generator-disjoint    [PENDING]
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
- Block 2 RGB Pipeline implemented and finalized (`src/rgb/`):
  - Branch A (Lab Local Correlation Maps): CIE Lab conversion, 7×7 Pearson local correlation maps ($L$-$a$, $L$-$b$, $a$-$b$).
  - Branch B (Active: PiD YCbCr Residuals; Research: NQP): PiD YCbCr ($s=0.2$) residual extraction finalized as active representation (DEC-015), deterministic, non-degenerate (~15% zero fraction). 100-image screening harness completed across 8 configurations; NQP retained as research-only probe for reproducibility.
  - Branch C (Final Representation Validation): quality control suite, structure, range, and 1:1 Block 1 ID alignment validation.
  - Orchestration & integration: `RGBPipeline`, `RGBDataset` on-the-fly data loader for Block 3 ablations A–D directly from Block 1 Parquet images. Zero redundant image datasets created.
- Block 2 RGB test suite verified: **30/30 PASS** (`src/rgb/tests/run_tests.py`), including on-the-fly `RGBDataset` integration across all four ablation configurations.
- Total repository test suite: **142/142 PASS** (Block 1: 23, Forensics: 89, RGB: 30).

- Block 2 AE data interface (`src/ae/dataset.py`, `src/ae/loader.py`) and Dual AE / Hybrid AE v2 pipeline (`src/ae/`) implemented and unit-tested (`src/ae/tests/`).
- Experiment registry (`src/experiments/`), training framework (`src/training/`), late fusion (`src/fusion/`), and Block 4 evaluation framework (`src/evaluation/`) implemented and unit-tested (`tests/`).
- Forensics Block 3 validation runs: **44/44 registered experiments completed** (`outputs/experiments/forensic_*`).

---

# 19. Current Pending Work

1. Remove deprecated `rgb_mobilenet_v3_large_mode_D_r256_f100` entry from `src/experiments/registry.py` (DEC-016).
2. Audit and optimize training/testing runtime and complete full-scale RGB CNN training (`src/rgb/train_run.py`).
3. Execute full-scale AE / Hybrid AE v2 training (`src/ae/train_run.py`).
4. Execute untouched 45,000-image test evaluations (`src/forensics/test_run.py`, `src/rgb/test_run.py`, `src/ae/test_run.py`) and Late Fusion calibration/testing (`src/fusion/cli.py`, `src/fusion/test_run.py`).
5. Execute Block 4 compression robustness sweeps and generator-disjoint evaluations.



---

# 20. Documentation Rule

This document describes the current verified project state.

Do not mark planned work as completed.

Do not convert hypotheses into facts.

Do not remove failed experiments or discovered problems from project history merely because they were inconvenient.

For historical changes, see `CHANGELOG.md`.

For finalized methodological decisions, see `DECISIONS.md`.

