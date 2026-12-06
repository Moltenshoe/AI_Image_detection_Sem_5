# AI Image Detection — Semester 5 Minor Project

A modular research project for detecting AI-generated images using a **data-efficient, low-complexity combination of low-level forensic features, spatial RGB representations, and dual class-specific autoencoders**.

> **Current project status (2026-12-06):**
> - **Block 1** (canonical preprocessing & training materialization) and **Block 2** (Forensic 111-feature bank, on-the-fly RGB Lab/PiD pipeline, and AE data interface) are **implemented and unit-tested**.
> - **Block 3 & Block 4** training, evaluation, and late-fusion frameworks are **implemented**.
> - **Forensics validation runs:** **44/44** registered experiments completed (`outputs/experiments/forensic_*`).
> - **RGB training:** **Not completed** — the first full-scale run (`rgb_mobilenet_v3_small_mode_A_r256_f100`) was interrupted during execution (`outputs/experiments/rgb_run_summary.json`). Training/testing runtime optimization is pending.
> - **AE / Hybrid AE v2 full-scale training, Late Fusion calibration, and 45,000-image Test evaluations:** **Not yet executed at full scale**.

---

## 1. Research Objective

The central research question is:

> **Can carefully selected low-level forensic evidence provide useful AI-image detection while minimizing training image count, feature count, model complexity, and inference cost, while remaining useful on unseen generators and compressed images?**

The project focuses on the **performance–efficiency trade-off**:
- How much training data is actually needed (`10%–100%`)?
- How many forensic features are actually useful (`111, 64, 32, 16, 8`)?
- How much redundancy exists across forensic branches?
- How much model complexity is necessary (tabular GBDTs/MLP vs. lightweight CNNs vs. dual autoencoders)?
- How well do representations generalize to unseen generators and under controlled JPEG compression?

---

## 2. Four-Block Architecture

```mermaid
flowchart TD
    RAW["Raw Defactify Dataset (96,000 images)<br/>train=42k | validation=9k | test=45k"]
    B1["Block 1: Data Loading & Preprocessing<br/>Centered square crop -> 256x256 cv2.INTER_AREA (RGB uint8)"]
    RAW --> B1

    subgraph B2["Block 2: Three Independent Pathways"]
        direction LR
        F2["Forensic Pipeline<br/>Branches A-E (111 feats) + Branch F (mRMR)<br/>Persisted: data/forensic_dataset/"]
        R2["RGB Pipeline<br/>Lab 7x7 corr + PiD YCbCr (s=0.2)<br/>On-the-fly Modes A-D (no duplicate dataset)"]
        A2["AE Data Interface<br/>Real (label_a=0), AI (label_a=1),<br/>Shared Eval (class_filter=None)"]
    end

    B1 --> F2
    B1 --> R2
    B1 --> A2

    subgraph B3["Block 3: Independent Model Training"]
        direction LR
        F3["Forensic Models<br/>LightGBM, XGBoost, CatBoost,<br/>LogReg, TinyMLP"]
        R3["RGB CNN Models<br/>MobileNetV3-Small, ShuffleNetV2<br/>(MobileNetV3-Large removed: DEC-016)"]
        A3["Dual AE & Hybrid AE v2<br/>Pixel CAE + Frozen MobileNetV3<br/>Feature AE + Hybrid Fusion"]
    end

    F2 --> F3
    R2 --> R3
    A2 --> A3

    F3 -->|"PREDICTION_COLUMNS"| FUS["Post-Hoc Late Fusion (src/fusion/)<br/>Equal / Learned Weighted / Logistic Stacking"]
    R3 -->|"PREDICTION_COLUMNS"| FUS
    A3 -->|"PREDICTION_COLUMNS"| FUS

    F3 --> B4["Block 4: Evaluation & Experiments<br/>Metrics, Per-Generator, Compression, Budgets, Untouched Test"]
    R3 --> B4
    A3 --> B4
    FUS --> B4
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full system specification.

---

## 3. Dataset & Splits

**Primary Dataset:** Defactify Image Dataset (`data/defactify/data/`, **96,000 images**, treated as immutable raw data):
- **Train:** 42,000 images (7,000 real, 35,000 AI-generated)
- **Validation:** 9,000 images
- **Test:** 45,000 images
- **Binary Target (`Label_A`):** `0 = real`, `1 = AI-generated`
- **Generator Metadata (`Label_B`, audit/eval only — never detector input):** `0 = Real`, `1 = SD2.1`, `2 = SDXL`, `3 = SD3`, `4 = DALL-E3`, `5 = Midjourney`

### Block 1 Preprocessing (`src/data/`)
All images pass through the identical deterministic pipeline (`DEC-008`, `DEC-010`):
1. Largest centered square crop (`side = min(W, H)`)
2. Area-based resize to `256 x 256` (`cv2.INTER_AREA`, `PREPROCESSING_VERSION = "v2"`)
3. RGB `uint8` output

Training images are materialized once under `data/processed/train/`; validation and test images are preprocessed identically on demand (`SplitImageDataset`, `DefactifyDataset`). See [`docs/BLOCK_1_DATA_PIPELINE.md`](docs/BLOCK_1_DATA_PIPELINE.md).

---

## 4. Block 2 — Three Independent Pathways

1. **Forensic Pipeline ([`docs/FORENSIC_PIPELINE.md`](docs/FORENSIC_PIPELINE.md)):**
   - **111 canonical scalar features** across five branches: `A` Frequency/Synthbuster (34), `B` 3-level Haar DWT (30), `C_LBP` Uniform LBP (16), `D_MFR` 3×3 Median Filter Residual (5), `E` JPEG/DCT/Phase/Grid (26).
   - **Branch F (`src/forensics/branch_f/`):** Train-only relevance, redundancy, and mRMR selection for budgets `111, 64, 32, 16, 8`.
   - Materialized training bank at `data/forensic_dataset/` (`ForensicDataset`); on-demand validation/test extraction cached in `outputs/feature_cache/`.
2. **RGB Pipeline ([`docs/RGB_PIPELINE.md`](docs/RGB_PIPELINE.md)):**
   - Computes **Branch A** (CIE Lab `7x7` local Pearson correlation maps, 3ch) and **Branch B** (PiD BT.601 YCbCr `s=0.2` signed residuals, 3ch; `DEC-015`) **on the fly** via `RGBDataset` / `RGBSplitDataset`. **Branch C** validates shapes, ranges, and 1:1 ID alignment.
   - Input modes: `A` (3ch RGB), `B` (6ch RGB+Lab), `C` (6ch RGB+PiD), `D` (9ch RGB+Lab+PiD). Zero duplicate image dataset is created.
3. **Autoencoder (AE) Data Interface ([`docs/AE_PIPELINE.md`](docs/AE_PIPELINE.md)):**
   - `RealAEDataset` (`label_a == 0`), `AIAEDataset` (`label_a == 1`), and shared `AEDataset` (`class_filter=None`) read directly from Block 1 images with zero duplication.

See [`docs/BLOCK_2_DUAL_PIPELINE.md`](docs/BLOCK_2_DUAL_PIPELINE.md).

---

## 5. Block 3 — Independent Models & Late Fusion

- **Forensic Models (`src/training/models.py`, `src/forensics/train_run.py`):**
  - LightGBM (`small`, `large`), XGBoost, CatBoost, Logistic Regression, and TinyMLP (`small`, `large`). **44 registered experiments** (budgets, models, branch ablations, training fractions).
- **RGB CNN Models (`src/training/models.py`, `src/rgb/train_run.py`):**
  - **Active Matrix:** MobileNetV3-Small and ShuffleNetV2 (`small` `x0_5`, `large` `x1_5`) across Modes A–D, resolutions `{128, 192, 224, 256}`, and fractions `{0.1, 0.25, 0.5, 1.0}` (**12 active experiments**).
  - **Finalized Decision (`DEC-016`):** `MobileNetV3-Large` is removed from the RGB experiment matrix. *(Note: `src/experiments/registry.py` still contains 1 deprecated `rgb_mobilenet_v3_large_mode_D_r256_f100` entry pending code cleanup.)*
- **Dual Autoencoders & Hybrid AE v2 ([`docs/AE_PIPELINE.md`](docs/AE_PIPELINE.md), `src/ae/`):**
  - Independent Real AE and AI AE instances for **Pixel CAE** (`ConvolutionalAutoencoder`, `2,103,779` params each), **Feature AE** (`FeatureAutoencoder` on frozen pretrained `MobileNetV3-Large` 960-d or `MobileNetV3-Small` 576-d embeddings), and **Hybrid AE v2** (`FusionClassifier` + `HybridDetectorBundle`). Scored via $\log(\text{error}_{\text{real}} + \epsilon) - \log(\text{error}_{\text{ai}} + \epsilon)$ (positive = AI). **5 registered experiments**.
- **Post-Hoc Late Fusion (`src/fusion/`):**
  - Combines standardized `PREDICTION_COLUMNS` (`sample_idx, image_id, split, label_a, label_b, generator_name, raw_score`) across independent Forensics, RGB, and AE predictions via `ScoreCalibrator` (`platt`, `minmax`, `none`) + `equal_weight`, `learned_weighted`, or `logistic_stacking`.

See [`docs/BLOCK_3_MODELS.md`](docs/BLOCK_3_MODELS.md).

---

## 6. Data Splits, Leakage Controls & Evaluation Protocol

- **3-Way Disjoint Validation Partition (`split_validation_three_way`):**
  - `ae_val` (40% = 3,600): AE early stopping & checkpoint selection.
  - `fusion_cal` (30% = 2,700): Score calibration & fusion fitting.
  - `threshold_sel` (30% = 2,700): Untouched validation partition for frozen threshold selection.
- **Untouched Test Split:** The 45,000-sample `test` split is never used for training, feature selection, calibration, or threshold selection.
- **Evaluation Scope (`src/evaluation/`, `src/*/test_run.py`):** Binary metrics (ROC-AUC, PR-AUC, balanced accuracy, F1, TPR@1%/5%FPR), per-generator breakdown, symmetric JPEG compression robustness (`Clean, Q95, Q80, Q60, Q40, Q20`), efficiency profiling, and late-fusion complementarity.

See [`docs/BLOCK_4_EVALUATION.md`](docs/BLOCK_4_EVALUATION.md), [`docs/EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md), and [`docs/SCIENTIFIC_CONTROLS.md`](docs/SCIENTIFIC_CONTROLS.md).

---

## 7. Repository Structure

```text
.
├── data/                       # Immutable raw data (defactify/) & derived datasets (processed/, forensic_dataset/)
├── docs/                       # Architecture, pipeline specifications, guides, and status docs
├── docs_images/                # Static overview diagrams (historical PNGs)
├── outputs/                    # Experiment checkpoints, logs, feature caches, and evaluation outputs
├── src/
│   ├── ae/                     # Block 2-4 Dual Pixel/Feature AE & Hybrid AE v2 pipeline
│   ├── analysis/               # Dataset integrity and confound audit scripts/reports
│   ├── data/                   # Block 1 preprocessing, loaders, materializer, SplitImageDataset
│   ├── evaluation/             # Block 4 metrics, per-generator analysis, robustness, reporting
│   ├── experiments/            # ExperimentConfig and ExperimentRegistry
│   ├── forensics/              # Block 2 Branches A-F, ForensicDataset, Block 3/4 runners
│   ├── fusion/                 # Unified 3-pipeline late fusion, calibration, and test runner
│   ├── rgb/                    # Block 2 Branches A-C, RGBDataset/RGBSplitDataset, Block 3/4 runners
│   └── training/               # Shared model wrappers, trainers, feature cache, resource safety
├── tests/                      # Framework, pretraining audit, Block 4, and late-fusion tests
├── AGENTS.md                   # Repository operating rules
├── CHANGELOG.md                # Historical project changelog
├── DECISIONS.md                # Finalized methodological decisions (DEC-001 .. DEC-016)
├── PROJECT.md                  # Current project state
└── README.md                   # This overview
```

---

## 8. Execution Entry Points

All training and test evaluation runners can be executed directly with `.venv/bin/python` (or VS Code **Run Python File**). See [`docs/TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) for configuration options and resource-safety settings.

- **Training (Validation-Only):**
  - Forensics: `.venv/bin/python src/forensics/train_run.py`
  - RGB: `.venv/bin/python src/rgb/train_run.py`
  - AE / Hybrid AE v2: `.venv/bin/python src/ae/train_run.py`
- **Standalone Test Evaluation (Untouched Test Split):**
  - Forensics: `.venv/bin/python src/forensics/test_run.py`
  - RGB: `.venv/bin/python src/rgb/test_run.py`
  - AE: `.venv/bin/python src/ae/test_run.py`
  - Late Fusion Calibration (Val only): `.venv/bin/python -m src.fusion.cli ...`
  - Late Fusion Test: `.venv/bin/python src/fusion/test_run.py`
- **Block 1 & Block 2 Unit Test Suites:**
  - `.venv/bin/python src/data/tests/run_tests.py` (23 tests)
  - `.venv/bin/python src/forensics/tests/run_tests.py` (89 tests)
  - `.venv/bin/python src/rgb/tests/run_tests.py` (30 tests)

---

## 9. Current Status, Limitations & Pending Work

| Component | Implementation | Execution / Verification Status |
|---|---|---|
| Block 1 (Data & Preprocessing) | Complete | 42,000 train materialized; 23/23 tests PASS |
| Block 2 — Forensics (A–F) | Complete | 42k × 111 materialized; 89/89 tests PASS |
| Block 2 — RGB (On-the-fly A–C) | Complete | Modes A–D verified; 30/30 tests PASS |
| Block 2 — AE Data Interface | Complete | Unit-tested in `src/ae/tests/` |
| Block 3 — Forensics Training | Complete | **44/44 validation runs completed** |
| Block 3 — RGB Training | Implemented | **Not completed** (1st run interrupted; runtime audit pending) |
| Block 3 — AE / Hybrid AE v2 | Implemented | **Not executed at full scale** |
| Block 4 & Late Fusion | Implemented | **No full-scale 45k test evaluations completed** |

**Known Limitations & Pending Work:**
1. **Training/testing runtime optimization:** Framework audit and runtime optimization for GPU/DataLoader throughput remain pending.
2. **RGB registry cleanup:** `src/experiments/registry.py` still contains `rgb_mobilenet_v3_large_mode_D_r256_f100` despite DEC-016.
3. **Generator overlap:** Defactify `train`, `validation`, and `test` share the same 5 AI generator families (`1..5`); unseen-generator generalization requires leave-one-generator-out execution.

---

## 10. Research References & Documentation Policy

- Research references are maintained in [`docs/RESEARCH_REFERENCES.md`](docs/RESEARCH_REFERENCES.md).
- Full module inventory: [`docs/MODULE_MAP.md`](docs/MODULE_MAP.md).
- Detailed status tracker: [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).
- Source code under `src/` and active configs in `src/experiments/registry.py` are the primary source of implementation truth.
