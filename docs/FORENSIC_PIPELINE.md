# Forensic Pipeline

## 1. Objective

The forensic pipeline captures low-level signal, frequency, texture, residual, and compression-response evidence to distinguish real and AI-generated images without using semantic metadata or generator identifiers.

The canonical pipeline consists of five evidence domains:

```text
A  Frequency & Periodicity
B  Haar Wavelet
C  Local Texture
D  Residual / Noise
E  JPEG / Compression-Aware
```

---

## 2. Canonical Pool (111 Features)

```text
A  Frequency:                34 (A1 FFT = 4, A2 Synthbuster = 30)
B  Haar Wavelet:             30 (3-level 2D Haar DWT subband statistics)
C_LBP Texture:               16 (Rotation-invariant uniform LBP)
D_MFR Residual:               5 (3×3 Median filter residual statistics)
E  Compression-aware:        26 (E1 DCT = 10, E2 Response = 8, E3 Phase = 4, E4 Grid = 4)
──────────────────────────────────────────────────────────────────────────────────────────
Total Canonical Pool:       111 features
```

- **Implementation:** `src/forensics/pipeline.py` (`ForensicPipeline`).
- **Materialized Training Bank:** `data/forensic_dataset/features.parquet` (42,000 rows × 111 float32 features + 11 metadata columns), consumed via `ForensicDataset` (`src/forensics/dataset.py`).
- **Validation & Test Extraction:** Extracted and cached on demand under `outputs/feature_cache/` via `load_or_extract_forensic_split` (`src/training/forensic_features.py`).
- **Ablation Alternatives (Isolated, Not in Canonical 111 Pool):** `C_GLCM` (24), `C_LBP_EDGE` (16), `D_HIGHPASS` (5), `D_LAPLACIAN` (5).

---

## 3. Feature Analysis & Selection (Branch F)

Implemented in `src/forensics/branch_f/`:
- **Train-Only Isolation (DEC-012):** Validity checks, univariate effective ROC-AUC, Mutual Information, 111×111 Pearson/Spearman redundancy matrices, branch complementarity, generator stability, compression sensitivity, and mRMR ranking are computed strictly on `train` data.
- **Canonical Feature Budgets:** `111`, `64`, `32`, `16`, and `8` features, materialized in `data/forensic_dataset/selected/features_{8,16,32,64,111}.parquet` and `selected_features_{8,16,32,64,111}.json`.
- **Branch Documentation:**
  - A → [`BRANCH_A_FREQUENCY.md`](BRANCH_A_FREQUENCY.md)
  - B → [`BRANCH_B_WAVELET.md`](BRANCH_B_WAVELET.md)
  - C → [`BRANCH_C_TEXTURE.md`](BRANCH_C_TEXTURE.md)
  - D → [`BRANCH_D_RESIDUAL.md`](BRANCH_D_RESIDUAL.md)
  - E → [`BRANCH_E_JPEG.md`](BRANCH_E_JPEG.md)
  - F → [`FEATURE_ANALYSIS_SELECTION.md`](FEATURE_ANALYSIS_SELECTION.md)

---

## 4. Block 3 Forensic Models & Registered Experiments

Implemented in `src/training/models.py` and registered in `src/experiments/registry.py` (**75 registered forensic experiments**):

- **Model Architectures:**
  - `lightgbm` (`LightGBMClassifierWrapper`, `small` and `large`; historical checkpoint compatibility only, not in the active registry)
  - `xgboost` (`XGBoostClassifierWrapper`, `default`)
  - `catboost` (`CatBoostClassifierWrapper`, `default`)
  - `logistic_regression` (`LogisticRegressionWrapper`, `default`)
  - `tiny_mlp` (`TinyMLP`, `small` `[64, 32]` and `large` `[256, 128, 64]`, with train-only standardization buffers)
- **Experiment Groups (75 total):**
  - `forensic_models` (2): `tiny_mlp` small/large at `b=111`, `r=256`, `f=100%`.
  - `forensic_budgets` (15): `xgboost`, `catboost`, `logistic_regression` across feature budgets `{111, 64, 32, 16, 8}` at `r=256`, `f=100%`.
  - `forensic_fractions` (6): `xgboost`, `catboost`, `logistic_regression` at `f=50%` and `f=75%`, `b=111`.
  - `forensic_branches` (16): `xgboost` and `logistic_regression` on `A`, `B`, `C_LBP`, `D_MFR`, `E`, `AB`, `ABE`, `ABCD`.
  - `forensic_pca` (36): `xgboost` and `logistic_regression` across the eight branch sets (two PCA sizes each) plus `b111` PCA55/PCA83.

---

## 5. Training, Prediction & Evaluation Contracts

- **Training Runner:** `src/forensics/train_run.py` (CPU, 4 threads). Produces `config.json`, `checkpoints/`, `selected_features.json`, `feature_selection_metadata.json`, `training_history.json`, `validation_results.json`, `validation_predictions.parquet` (`PREDICTION_COLUMNS`), `experiment_metadata.json`, and `train.log` under `outputs/experiments/<experiment_id>/`.
- **Test Evaluation Runner:** `src/forensics/test_run.py`. Loads frozen checkpoint + selected feature list + frozen threshold from `validation_results.json`, evaluates on the untouched `test` split, and writes Block 4 artifacts under `outputs/evaluation/forensic/<experiment_id>/`.
- **Current Status:**
  - **Training & Validation:** All **75/75** registered forensic experiments have `status: "completed"` under `outputs/experiments/` (validation metrics and `validation_predictions.parquet` generated).
  - **Final Test Evaluation:** **Complete** — all **75/75** experiments were evaluated on the full 45,000-image test split with frozen `threshold_sel_2700` thresholds (`outputs/phase7_test_evaluation_v1/`). No test labels or metadata entered inference.
  - **Audits:** Phase 8 reproduced the leading checkpoints on all 42,000 training rows with zero metric discrepancies. Phase 9 audited training dynamics, score shift, threshold portability and error complementarity; MLP-small is the leading balanced candidate (test ROC-AUC 0.9616, balanced accuracy 0.8977), but no unseen-generator generalisation has been demonstrated. See [`PHASE9_REPORT.md`](../outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md).
