# Project Status

Last documented status: **2026-12-06**

---

## Completed & Verified

### Block 1 — Data Ingestion & Preprocessing
- Raw-data loading and deterministic verification (`src/data/loader.py`, `src/data/split_dataset.py`).
- Canonical preprocessing finalized (DEC-008, DEC-010: largest centered square crop -> `256 x 256` `cv2.INTER_AREA` -> RGB `uint8` in `src/data/preprocessing.py`).
- Block 1 training dataset materialized at `data/processed/train/` (42,000 images, `manifest.json`).
- Test suite: **23/23 PASS** (`src/data/tests/run_tests.py`).

### Block 2 — Three-Pathway Image Analysis
1. **Forensic Pipeline (`src/forensics/`):**
   - Branches A–E (111 canonical features) + Branch F (mRMR selection for budgets `111, 64, 32, 16, 8`) + `data/forensic_dataset/` materialized (42,000 rows, 84 MB) + `ForensicDataset`.
   - Test suite: **89/89 PASS** (`src/forensics/tests/run_tests.py`).
2. **RGB Pipeline (`src/rgb/`):**
   - Branch A (Lab `7x7` local correlation maps), Branch B (active PiD BT.601 YCbCr `s=0.2` residuals, DEC-015; NQP retained research-only), Branch C (validation), and on-the-fly `RGBDataset` / `RGBSplitDataset` (Modes A–D, zero duplicate image datasets).
   - Test suite: **30/30 PASS** (`src/rgb/tests/run_tests.py`).
3. **AE Data Interface (`src/ae/dataset.py`, `src/ae/loader.py`):**
   - `AEDataset`, `RealAEDataset` (`label_a==0`), `AIAEDataset` (`label_a==1`), `AEDictAdapter` (`class_filter=None`), and compact feature cache (`src/ae/feature_dataset.py`), unit-tested in `src/ae/tests/`.

### Block 3 — Forensic Model Training (Validation)
- **44/44 registered forensic experiments completed** via `src/forensics/train_run.py` (`outputs/experiments/forensic_*`, with `validation_results.json` and `validation_predictions.parquet`).

### Block 3 & 4 — Frameworks & Runners Implemented
- Experiment configuration & registry (`src/experiments/`).
- RGB CNN training/test runners (`src/rgb/train_run.py`, `src/rgb/test_run.py`).
- Dual AE & Hybrid AE v2 models, trainers, inference, and runners (`src/ae/`).
- Unified Late Fusion (`src/fusion/`) and Block 4 evaluation framework (`src/evaluation/`).
- Integration tests in `tests/` (`test_block4_verification.py`, `test_experiment_framework.py`, `test_forensic_train_run.py`, `test_late_fusion_and_alignment.py`, `test_pretraining_audit.py`, `test_test_runners.py`) and `src/ae/tests/`.

---

## Pending / Incomplete

1. **RGB Experiment Registry Cleanup (DEC-016):**
   - `MobileNetV3-Large` is finalized as removed from the active RGB experiment matrix (DEC-016). `src/experiments/registry.py` still contains `rgb_mobilenet_v3_large_mode_D_r256_f100` (13 total RGB entries; 12 active).
2. **Full-Scale RGB Training (`src/rgb/train_run.py`):**
   - **Not completed.** The first full-scale RGB run (`rgb_mobilenet_v3_small_mode_A_r256_f100`) was interrupted during execution (`outputs/experiments/rgb_run_summary.json`: `completed: 0, interrupted: 1`). Framework runtime audit/optimization is still pending.
3. **Full-Scale AE / Hybrid AE v2 Training (`src/ae/train_run.py`):**
   - **Not executed at full scale** (42,000 train / 9,000 val).
4. **Full-Scale Test Evaluations (`src/*/test_run.py`, `src/fusion/test_run.py`):**
   - **Not completed.** `outputs/evaluation/forensic/forensic_lgb_small_b111_r256_f100/` is empty; no 45,000-image test evaluation or late-fusion calibration/testing has been completed.
5. **Block 4 Compression Robustness & Generator-Disjoint Runs:**
   - Compression robustness (`Clean, Q95, Q80, Q60, Q40, Q20`) and leave-one-generator-out sweeps remain to be executed on trained models.
