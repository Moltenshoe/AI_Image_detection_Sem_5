# Project Status

Last documented status: **2026-12-07**

> **Note (2026-12-08):** this file predates the RGB v2 training/evaluation completion and the Phase 1/Phase 2 audits. The authoritative current status is [`PROJECT.md`](../PROJECT.md) §1; the current research direction is [`GENERALIZATION_ROADMAP.md`](GENERALIZATION_ROADMAP.md) (DEC-018). The block summaries below remain accurate as far as they go.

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
2. **RGB Pipeline (`src/rgb/`) — redesigned (DEC-017):**
   - Active inputs: three-channel RGB-only and six-channel RGB+PiD (RGB then PiD channels), with PiD (DEC-015 implementation, unchanged) computed after target-resolution resize. Historical Lab implementation/artifacts are retained but excluded from active datasets, runners, registry, and cache. Lab was removed from active use because its cache storage requirements were impractical for the available hardware/storage.
   - Optional PiD cache is train/validation only, lossless, manifest/identity checked, bounded and atomically published; storage gate requires temporary overhead plus a 5 GiB reserve. Full cache has not been built and is not required for training (on-the-fly fallback).
   - Active registry: exactly 11 `rgb_v2_*` configurations + 5 unchanged AE/hybrid configurations.
   - **Implementation and lightweight verification complete** (registry resolution, channel contracts, all four backbones, resize-before-PiD, cache guards, runner wiring, manifest reference, output-path isolation); active suite `src/rgb/tests/test_pid_cache.py` 9/9 PASS. Full training remains pending.
3. **AE Data Interface (`src/ae/dataset.py`, `src/ae/loader.py`):**
   - `AEDataset`, `RealAEDataset` (`label_a==0`), `AIAEDataset` (`label_a==1`), `AEDictAdapter` (`class_filter=None`), and compact feature cache (`src/ae/feature_dataset.py`), unit-tested in `src/ae/tests/`.

### Block 3 — Forensic Model Training (Validation)
- **75/75 registered forensic experiments completed** via `src/forensics/train_run.py` (`outputs/experiments/forensic_*`, with `validation_results.json` and `validation_predictions.parquet`).

### Block 4 — Forensic Test Evaluation and Audits
- **75/75 experiments evaluated on the full 45,000-image test split** using frozen `threshold_sel_2700` thresholds (`outputs/phase7_test_evaluation_v1/`). No test labels, generator labels or metadata entered inference.
- **Phase 8** independently reproduced the three leading checkpoints on all 42,000 training rows with zero metric discrepancies.
- **Phase 9** completed the training-dynamics, generalisation and documentation audit (`outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md`). Key findings: MLP-small is the leading balanced candidate (test ROC-AUC 0.9616, balanced accuracy 0.8977); MLP-large shows mild post-epoch-28 overfitting and has the lowest FPR; XGB-PCA83 was still improving on validation log-loss at round 299. Validation-to-test degradation is dominated by class-conditional score shift and generator-specific difficulty, not by threshold choice (retrospective test-oracle gain only 0.0016–0.0068 balanced accuracy). No unseen-generator generalisation has been demonstrated.
- **Phase 10** completed a read-only training-history audit for 123 root-qualified runs: 15,894 saved/recovered history records, 278 existing split-metric rows, and 1,725 per-generator records. It includes saved configurations, checkpoint-history curves, and paths to existing prediction artifacts; it did not train, infer, rescore, or modify historical experiment records. The 44 feature-order-mismatch runs remain flagged unreliable; Phase 7 test values are descriptive only. See [`training_dynamics_analysis.md`](../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md), [`missing_data_report.md`](../outputs/phase10_training_history_audit_v1/missing_data_report.md), and the [`integrity manifest`](../outputs/phase10_training_history_audit_v1/integrity_manifest.json).

### Block 3 & 4 — Frameworks & Runners Implemented
- Experiment configuration & registry (`src/experiments/`).
- RGB CNN training/test runners (`src/rgb/train_run.py`, `src/rgb/test_run.py`).
- Dual AE & Hybrid AE v2 models, trainers, inference, and runners (`src/ae/`).
- Unified Late Fusion (`src/fusion/`) and Block 4 evaluation framework (`src/evaluation/`).
- Integration tests in `tests/` (`test_block4_verification.py`, `test_experiment_framework.py`, `test_forensic_train_run.py`, `test_late_fusion_and_alignment.py`, `test_pretraining_audit.py`, `test_test_runners.py`) and `src/ae/tests/`.

---

## Pending / Incomplete

1. **Redesigned RGB experiment matrix (11 × `rgb_v2_*`):** implementation and lightweight verification are complete; **training has not started** and awaits a separate training-launch review/authorization.
2. **Full-Scale RGB Training (`src/rgb/train_run.py`):**
   - The redesigned 11-configuration matrix is untrained. Historical runs (completed Mode A; interrupted Lab-dependent Mode B in `outputs/rgb_ae_deduplicated_audit_retry0w_20261207_093600/`) are preserved as historical artifacts only — they are not results of the redesigned pipeline, and the Mode B run must not be resumed.
3. **Full-Scale AE / Hybrid AE v2 Training (`src/ae/train_run.py`):**
   - **Not executed at full scale** (42,000 train / 9,000 val).
4. **Remaining Full-Scale Test Evaluations (`src/rgb/test_run.py`, `src/ae/test_run.py`, `src/fusion/test_run.py`):**
   - Forensic test evaluation is complete (75/75). RGB, AE and late-fusion calibration/testing remain incomplete at full scale. Test data stays untouched until the evaluation stage.
5. **Block 4 Compression Robustness & Generator-Disjoint Runs:**
   - Compression robustness (`Clean, Q95, Q80, Q60, Q40, Q20`) and leave-one-generator-out sweeps remain to be executed on trained models.
6. **XGBoost training-history reporting:**
   - The persisted history is a single pseudo-epoch with `train_loss=NaN` and `best_epoch=0`, despite 300 boosted rounds and `best_iteration=299`. This is a reporting defect, not a different selected model; the writer should persist the full `evals_result()` and round metadata.
