# System Architecture

## 1. Purpose

This document defines the authoritative high-level architecture of the AI-generated image detection project, synchronized with the current implementation and finalized decisions.

The system is organized into four sequential blocks:

```mermaid
flowchart TD
    RAW["Raw Defactify Dataset<br/>data/defactify/data/ (96,000 images)<br/>train=42k, val=9k, test=45k"]
    B1["Block 1: Data Loading & Preprocessing<br/>Largest centered square crop -> 256x256 cv2.INTER_AREA (RGB uint8)<br/>Train materialized: data/processed/train/<br/>Val/Test: on-demand via SplitImageDataset"]

    RAW --> B1

    subgraph B2["Block 2: Image Analysis (3 Independent Pathways)"]
        direction LR
        B2_F["Forensic Pipeline<br/>Branches A-E (111 features) + Branch F (mRMR)<br/>Persisted: data/forensic_dataset/"]
        B2_R["RGB Pipeline<br/>RGB or RGB+PiD (approved s=0.2)<br/>RGBSplitDataset; optional train/validation PiD cache<br/>No duplicate image dataset"]
        B2_A["AE Data Interface<br/>RealAEDataset (label_a=0), AIAEDataset (label_a=1),<br/>Shared Eval AEDataset (class_filter=None)<br/>Reads Block 1 directly (zero duplication)"]
    end

    B1 --> B2_F
    B1 --> B2_R
    B1 --> B2_A

    subgraph B3["Block 3: Independent Model Training"]
        direction LR
        M_F["Forensic Models<br/>XGBoost, CatBoost,<br/>LogisticRegression, TinyMLP"]
        M_R["RGB CNN Models<br/>MobileNetV3-Small/Large, ShuffleNetV2-Small/Large<br/>RGB (3ch) or RGB+PiD (6ch), 11 configs"]
        M_A["Dual AE & Hybrid AE v2<br/>Pixel CAE (Real/AI) + Frozen MobileNetV3<br/>Feature AE (Real/AI) + Hybrid Fusion"]
    end

    B2_F --> M_F
    B2_R --> M_R
    B2_A --> M_A

    M_F -->|"PREDICTION_COLUMNS (raw_score)"| FUS["Post-Hoc Late Fusion (src/fusion/)<br/>Calibrated on fusion_cal (2,700 val)<br/>Thresholded on threshold_sel (2,700 val)"]
    M_R -->|"PREDICTION_COLUMNS (raw_score)"| FUS
    M_A -->|"PREDICTION_COLUMNS (raw_score)"| FUS

    M_F --> B4
    M_R --> B4
    M_A --> B4
    FUS --> B4["Block 4: Evaluation & Experiments<br/>Metrics, Per-Generator, Compression Robustness,<br/>Data/Feature Budgets, Efficiency, Untouched Test"]
```

---

## 2. Block Boundaries & Output Contracts

### Block 1 — Data Loading and Preprocessing
- **Input:** Raw Defactify Parquet dataset (`data/defactify/data/`, 96,000 images: 42,000 train, 9,000 validation, 45,000 test; binary `Label_A`: `0=real`, `1=AI-generated`; `Label_B`: `0=Real, 1=SD2.1, 2=SDXL, 3=SD3, 4=DALL-E3, 5=Midjourney`).
- **Canonical Preprocessing (`src/data/preprocessing.py`, DEC-008, DEC-010):** Largest centered square crop followed by `256 x 256` area-based downsampling (`cv2.INTER_AREA`) to RGB `uint8` (`PREPROCESSING_VERSION = "v2"`).
- **Storage Policy (DEC-009):** Training images are materialized once under `data/processed/train/` (`part-*.parquet` with `image_rgb` and `label_a`, plus `manifest.json`). Validation and test images are preprocessed identically on demand via `DefactifyDataset` (`src/data/loader.py`) or `SplitImageDataset` (`src/data/split_dataset.py`).
- **Sample Identity & Metadata Isolation:** `SplitImageDataset` assigns deterministic `sample_idx` and split-scoped `image_id` (`train_XXXXXX`, `validation_XXXXXX`, `test_XXXXXX`). `Label_B`, `generator_name`, and `Caption` are never passed as detector inputs.

### Block 2 — Image Analysis (Three Independent Pathways)
Block 2 provides three independent pathways with distinct output contracts:

1. **Forensic Pipeline (`src/forensics/`):**
   - Extracts **111 canonical scalar float32 features** across Branches A–E (`A=34, B=30, C_LBP=16, D_MFR=5, E=26`), performs train-only analysis and mRMR selection (Branch F, budgets `111, 64, 32, 16, 8`), and persists the training feature bank under `data/forensic_dataset/` (`ForensicDataset` reader). Validation/test forensic features are extracted and cached on demand under `outputs/feature_cache/`.
2. **RGB Pipeline (`src/rgb/`):**
   - Active inputs are RGB `[3,R,R]` and RGB+PiD `[6,R,R]` (RGB then PiD channels). The approved PiD BT.601 `s=0.2` residual is computed after target-resolution resizing; optional lossless cache is limited to deduplicated train/validation and gated by integrity checks plus a 5 GiB reserve. Historical Lab code/artifacts are retained but inactive. **No duplicate RGB image dataset is created.**
3. **Autoencoder (AE) Data Interface (`src/ae/dataset.py`, `src/ae/loader.py`):**
   - Provides class-filtered training datasets (`RealAEDataset` for `label_a == 0`, `AIAEDataset` for `label_a == 1`) and shared unfiltered evaluation datasets (`AEDataset` / `AEDictAdapter` with `class_filter=None`) reading directly from Block 1 images with zero duplication.

### Block 3 — Independent Model Training & Post-Hoc Fusion
Block 3 trains three independent model families (`src/forensics/train_run.py`, `src/rgb/train_run.py`, `src/ae/train_run.py`) using `ExperimentConfig` (`src/experiments/config.py`) and `build_default_registry()` (`src/experiments/registry.py`):

- **Forensic Models:** the active registry uses XGBoost, CatBoost, Logistic Regression and TinyMLP (small/large); the retained LightGBM wrapper is for historical checkpoint compatibility and has no active registry entries.
- **RGB CNN Models:** active registry has exactly 11 configurations: RGB-only and RGB+PiD MobileNetV3-Small baselines; MobileNetV3-Large and ShuffleNetV2 small/large RGB+PiD backbone variants; three resolutions; and three training fractions. Six-channel stems preserve RGB weights and zero-initialize PiD weights. Five AE/hybrid registrations are unchanged.
- **Dual AE & Hybrid AE v2 Models (`src/ae/`):** Independent Real & AI Pixel CAEs (`ConvolutionalAutoencoder`), optional frozen MobileNetV3 feature extractor (`mobilenet_v3_large` 960-d / `mobilenet_v3_small` 576-d) + Real & AI Feature AEs (`FeatureAutoencoder`), and Hybrid AE v2 `FusionClassifier`.
- **Late Fusion (`src/fusion/`):** Operates **after** independent model predictions are available, combining standardized `PREDICTION_COLUMNS` (`sample_idx, image_id, split, label_a, label_b, generator_name, raw_score`) using `ScoreCalibrator` + `EqualWeightFusion`, `LearnedWeightedFusion`, or `LogisticStackingFusion`.

### Block 4 — Evaluation & Experiments
Implemented in `src/evaluation/`, `src/fusion/`, `src/ae/evaluation.py`, and standalone `test_run.py` runners:
- Enforces the 3-way disjoint validation split (`3,600 ae_val / 2,700 fusion_cal / 2,700 threshold_sel`) and keeps the `45,000`-sample `test` split untouched until final evaluation with frozen thresholds.
- Computes binary metrics (ROC-AUC, PR-AUC, balanced accuracy, precision, recall, F1, TPR@FPR), per-generator metrics, compression/perturbation robustness (`src/evaluation/robustness.py`, `src/ae/robustness.py`), efficiency metrics, and late-fusion complementarity (`src/fusion/evaluation.py`).

---

## 3. Current Implementation vs. Execution Status

| Stage | Implementation Status | Execution / Verification Status |
|---|---|---|
| **Block 1** | Complete (`src/data/`) | 42,000 train materialized; 23/23 data tests passed |
| **Block 2 — Forensics** | Complete (`src/forensics/`) | 42k × 111 materialized; 89/89 forensic tests passed |
| **Block 2 — RGB** | Active RGB/RGB+PiD input contract and optional guarded cache implemented (`src/rgb/`) | Lightweight verification complete (contracts, backbones, cache guards, runner wiring); full training pending |
| **Block 2 — AE Interface** | Complete (`src/ae/dataset.py`, `loader.py`) | Unit-tested in `src/ae/tests/` |
| **Block 3 — Forensics** | Complete (`src/forensics/train_run.py`) | **75/75 registered experiments completed** (validation), including 75 `best_checkpoint.pt` artifacts |
| **Block 3 — RGB** | Implemented (`src/rgb/train_run.py`) | **Not completed** (1st run `rgb_mobilenet_v3_small_mode_A_r256_f100` interrupted) |
| **Block 3 — AE / Hybrid AE v2** | Implemented (`src/ae/train_run.py`) | **Not executed at full scale** (unit/smoke-tested only) |
| **Block 4 — Forensic test** | Complete (`src/forensics/test_run.py`) | **75/75 experiments evaluated on all 45,000 test images** with frozen `threshold_sel_2700` thresholds; Phase 8 reproduced train metrics; Phase 9 audited the three leaders |
| **Block 4 — RGB/AE/Fusion** | Implemented (`src/evaluation/`, `src/fusion/`, `*/test_run.py`) | **Not executed at full scale** (unit-tested only) |
