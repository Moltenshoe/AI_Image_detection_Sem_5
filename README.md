# AI Image Detection — Semester 5 Minor Project

A modular research project for detecting AI-generated images using a **data-efficient, low-complexity combination of low-level forensic features, spatial RGB representations, and dual class-specific autoencoders**.

> **Current project status (2026-12-08):**
> - **Block 1** (canonical preprocessing & training materialization) and **Block 2** (Forensic 111-feature bank, RGB / RGB+PiD pipeline, and AE data interface) are **implemented and unit-tested**.
> - **Block 3 & Block 4** training, evaluation, and late-fusion frameworks are **implemented**.
> - **Forensics training and test:** **75/75** registered experiments trained on the 42,000-image train split, and **75/75** evaluated on the complete 45,000-image test split with frozen validation thresholds (`outputs/phase7_test_evaluation_v1/`).
> - **Phase 8/9 audits:** in-sample train performance was independently reproduced (Phase 8), and the three leading models were audited for overfitting, score shift, threshold portability and error complementarity (Phase 9: [`PHASE9_REPORT.md`](outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md)).
> - **Phase 10 training-history audit:** read-only extraction covers 123 root-qualified runs, preserving 15,894 history records, saved split/per-generator metrics, configurations, and references to existing prediction files ([analysis](outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md); [missing data](outputs/phase10_training_history_audit_v1/missing_data_report.md)). Phase 7 results remain descriptive only; 44 flagged historical runs are not performance-comparable.
> - **RGB redesign (DEC-017):** active RGB inputs are RGB-only (3ch) and RGB+PiD (6ch, PiD computed after target-resolution resize); Lab is removed from active registry/datasets/runners/cache (its cache storage requirements were impractical for the available hardware/storage), with historical Lab code and artifacts preserved. The active registry is exactly **11 `rgb_v2_*` RGB configurations + 5 unchanged AE/hybrid configurations**; implementation and lightweight verification are complete. **The 11/11 `rgb_v2_*` validation training runs completed on 2026-12-07** (sequential, from scratch, deduplicated train/validation manifests) and **train + test evaluation of all 11 models completed 2026-12-08** (`outputs/rgb_v2_final_evaluation_v1/`: 41,969 train + 44,988 test deduplicated samples, frozen `threshold_sel` thresholds; best test model `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100`, test ROC-AUC 0.9995).
> - **Phase 1/Phase 2 audits (2026-12-08):** an independent results audit recomputed every stored metric with zero discrepancies ([`audit/phase1_complete_results.md`](outputs/rgb_v2_final_evaluation_v1/audit/phase1_complete_results.md)); a leakage/shortcut investigation confirmed no metadata input leakage and no source-family crossing, but found a **perfect dataset shortcut** (original dimensions alone classify real vs AI at 100% accuracy) and noise-fragile PiD models ([`phase2_leakage_investigation.md`](outputs/rgb_v2_final_evaluation_v1/audit/phase2/phase2_leakage_investigation.md)). The 0.9995 ROC-AUC is valid for the Defactify test distribution but does not establish generalization.
> - **Current direction (DEC-018):** generalization beyond Defactify, with shortcut-controlled evaluation before further architecture development — see the [`Generalization Roadmap`](docs/GENERALIZATION_ROADMAP.md). Future experiments use `outputs/generalization_v1/`.
> - **Historical RGB runs:** completed Mode A and the partial Lab-dependent Mode B run are preserved as pre-redesign artifacts only; they are not results of the redesigned pipeline and the Mode B run must not be resumed.
> - **AE / Hybrid AE v2 full-scale training, Late Fusion calibration and AE/fusion test evaluations:** **Not yet executed at full scale**; RGB train+test evaluation is complete (see above), and test data stays untouched until its evaluation stage.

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
        R2["RGB Pipeline<br/>RGB or RGB+PiD (approved s=0.2)<br/>Optional guarded train/validation PiD cache"]
        A2["AE Data Interface<br/>Real (label_a=0), AI (label_a=1),<br/>Shared Eval (class_filter=None)"]
    end

    B1 --> F2
    B1 --> R2
    B1 --> A2

    subgraph B3["Block 3: Independent Model Training"]
        direction LR
        F3["Forensic Models<br/>XGBoost, CatBoost,<br/>LogReg, TinyMLP"]
        R3["RGB CNN Models<br/>MobileNetV3-Small/Large, ShuffleNetV2<br/>RGB or RGB+PiD (11 configs)"]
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
   - Active inputs are RGB-only (3 channels) and RGB+PiD (6 channels); PiD uses the approved BT.601 implementation (`s=0.2`) computed after target-resolution resizing. Optional lossless train/validation caching is storage-gated; test caching is forbidden. Historical Lab modules/artifacts are preserved but excluded from active datasets and inputs.
   - The active registry contains exactly 11 RGB configurations and five unchanged AE/hybrid configurations; see [`docs/RGB_PIPELINE.md`](docs/RGB_PIPELINE.md).
3. **Autoencoder (AE) Data Interface ([`docs/AE_PIPELINE.md`](docs/AE_PIPELINE.md)):**
   - `RealAEDataset` (`label_a == 0`), `AIAEDataset` (`label_a == 1`), and shared `AEDataset` (`class_filter=None`) read directly from Block 1 images with zero duplication.

See [`docs/BLOCK_2_DUAL_PIPELINE.md`](docs/BLOCK_2_DUAL_PIPELINE.md).

---

## 5. Block 3 — Independent Models & Late Fusion

- **Forensic Models (`src/training/models.py`, `src/forensics/train_run.py`):**
  - The active 75-experiment registry uses XGBoost, CatBoost, Logistic Regression, and TinyMLP (`small`, `large`) across budgets, branch ablations, training fractions and PCA variants. A LightGBM wrapper remains for historical checkpoint compatibility but is not in the active registry.
- **RGB CNN Models (`src/training/models.py`, `src/rgb/train_run.py`):**
  - **Active Matrix (exactly 11 configurations, distinct `rgb_v2_*` IDs):** RGB-only MobileNetV3-Small baseline and RGB+PiD MobileNetV3-Small baseline at 256px/100%; three RGB+PiD backbone variants (MobileNetV3-Large, ShuffleNetV2-Small `x0_5`, ShuffleNetV2-Large `x1_5`); three RGB+PiD resolution variants (128/192/224px, sharing the 256px baseline); three RGB+PiD training-fraction variants (10/25/50%, sharing the 100% baseline). RGB-only is 3-channel; RGB+PiD is 6-channel (RGB then PiD), with pretrained RGB stem weights preserved and PiD stem weights zero-initialized. PiD is computed after target-resolution resize; historical Lab inputs are inactive. The five AE/hybrid registrations are unchanged.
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
├── DECISIONS.md                # Finalized methodological decisions (DEC-001 .. DEC-017)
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
  - `.venv/bin/python -m unittest src.rgb.tests.test_pid_cache` (active RGB/PiD contract + cache suite)

---

## 9. Current Status, Limitations & Pending Work

| Component | Implementation | Execution / Verification Status |
|---|---|---|
| Block 1 (Data & Preprocessing) | Complete | 42,000 train materialized; 23/23 tests PASS |
| Block 2 — Forensics (A–F) | Complete | 42k × 111 materialized; 89/89 tests PASS |
| Block 2 — RGB (RGB / RGB+PiD) | Complete | Active inputs + optional cache verified; historical Lab inactive |
| Block 2 — AE Data Interface | Complete | Unit-tested in `src/ae/tests/` |
| Block 3 — Forensics Training | Complete | **75/75 validation runs completed** |
| Block 3 — RGB Training | Implemented (11-config redesign verified) | **Training not started** for the redesigned matrix; historical Mode A completed / Mode B partial results preserved |
| Block 3 — AE / Hybrid AE v2 | Implemented | **Not executed at full scale** |
| Block 4 — Forensic Test Evaluation | Complete | **75/75 experiments evaluated on all 45,000 test images** |
| Block 4 — RGB/AE/Fusion Test Evaluation | Implemented | **No full-scale test evaluations completed** |

**Best current forensic candidate (Phase 9 audit, comparative only):** MLP-small (`forensic_mlp_small_b111_r256_f100`) has the highest test ROC-AUC (0.9616) and balanced accuracy (0.8977) among the three audited leaders. MLP-large has the lowest false-positive rate but lower recall. These are not unbiased winner claims: the test split has now been used comparatively, and no unseen-generator generalisation has been demonstrated.

**Known Limitations & Pending Work:**
1. **Training/testing runtime optimization:** Framework audit and runtime optimization for GPU/DataLoader throughput remain pending.
2. **RGB training:** execute only when separately authorized and after current safety/preflight requirements; no new RGB experiment was trained during this implementation.
3. **Generator overlap:** Defactify `train`, `validation`, and `test` share the same 5 AI generator families (`1..5`); unseen-generator generalization requires leave-one-generator-out execution.

---

## 10. Research References & Documentation Policy

- Research references are maintained in [`docs/RESEARCH_REFERENCES.md`](docs/RESEARCH_REFERENCES.md).
- Full module inventory: [`docs/MODULE_MAP.md`](docs/MODULE_MAP.md).
- Detailed status tracker: [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).
- Source code under `src/` and active configs in `src/experiments/registry.py` are the primary source of implementation truth.
