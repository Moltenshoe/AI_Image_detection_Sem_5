# Block 3 — Models

## Status

**Implemented across all three independent pipelines (`src/training/`, `src/forensics/train_run.py`, `src/rgb/train_run.py`, `src/ae/train_run.py`) plus post-hoc late fusion (`src/fusion/`).**

### Execution Status Summary
- **Forensic models:** All **44/44** registered forensic experiments completed (validation metrics and predictions saved under `outputs/experiments/`).
- **RGB models:** **Not completed** — the first full-scale run (`rgb_mobilenet_v3_small_mode_A_r256_f100`) was interrupted during execution (`outputs/experiments/rgb_run_summary.json`).
- **AE / Hybrid AE v2 models:** **Not executed at full scale** (verified via unit/smoke tests only).
- **Unified Late Fusion:** **Not executed at full scale** (verified via unit tests only; requires completed individual pipeline models).

---

## Purpose

Block 3 consumes the Block 2 outputs/interfaces independently without modifying preprocessing or feature definitions:

```text
Block 2 Forensics (data/forensic_dataset/ & ForensicDataset) ──> Forensic Models
Block 2 RGB (RGBSplitDataset, on-the-fly Modes A-D)           ──> RGB CNN Models
Block 2 AE Interface (AEDataset / InMemoryFeatureDataset)     ──> Dual AE & Hybrid AE v2
                                                                        │
                                                                        ▼
                                                      Post-Hoc Late Fusion (src/fusion/)
```

---

## 1. Forensic Models (`src/training/models.py`, `src/forensics/train_run.py`)

Registered in `src/experiments/registry.py` (44 experiments):
- **LightGBM (`LightGBMClassifierWrapper`):** `small` (default `n_estimators=200` in budget/fraction runs or `100` in branch ablations, `num_leaves=31`, `max_depth=8`, `lr=0.05`) and `large` (`n_estimators=300`, `num_leaves=63`).
- **XGBoost (`XGBoostClassifierWrapper`):** `default` (`n_estimators=300`, `max_depth=6`, `lr=0.05`, `max_bin=256`).
- **CatBoost (`CatBoostClassifierWrapper`):** `default` (`iterations=500`, `depth=6`, `lr=0.05`).
- **Logistic Regression (`LogisticRegressionWrapper`):** `default` (`StandardScaler` + `LogisticRegression` with `c_grid=[0.01, 0.1, 1.0, 10.0]`).
- **TinyMLP (`TinyMLP`):** `small` (`hidden_dims=[64, 32]`, `dropout=0.2`) and `large` (`hidden_dims=[256, 128, 64]`, `dropout=0.2`), with train-only standardization buffers (`feature_mean`, `feature_std`), `BatchNorm1d`, `ReLU`, `AdamW`, `max_epochs=40`, `batch_size=128`.

---

## 2. RGB CNN Models (`src/training/models.py`, `src/rgb/train_run.py`)

Consume `RGBSplitDataset` across input modes `A` (3ch), `B` (6ch), `C` (6ch), `D` (9ch), resolutions `{128, 192, 224, 256}`, and training fractions `{0.1, 0.25, 0.5, 1.0}`:
- **MobileNetV3-Small (`MobileNetV3Classifier`, `variant="small"`):** `pretrained=False`, `dropout=0.2`, first conv adapted via `_adapt_first_conv` to `3/6/9` channels.
- **ShuffleNetV2 (`ShuffleNetV2Classifier`):** `small` (`shufflenet_v2_x0_5`) and `large` (`shufflenet_v2_x1_5`), `pretrained=False`, first conv adapted to `3/6/9` channels.
- **Optimizer / Schedule (from `registry.py`):** `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=4`, `min_lr=1e-6`), `max_epochs=20`, `batch_size=32` in registry (`INITIAL_BATCH_SIZE=16` in `src/rgb/train_run.py` for 4 GB VRAM safety).

### Finalized MobileNetV3-Large Removal (DEC-016)
- **Decision:** `MobileNetV3-Large` has been **removed from the active RGB experiment matrix**.
- **Registry Discrepancy Note:** `src/experiments/registry.py` (`build_default_registry()`) currently still contains `rgb_mobilenet_v3_large_mode_D_r256_f100` (1 of 13 RGB entries) and `src/training/models.py` retains `variant="large"` support. Documentation reflects the finalized 12-experiment active RGB matrix (MobileNetV3-Small + ShuffleNetV2 small/large); removing the registry entry is a separate code change.

---

## 3. Dual Autoencoders & Hybrid AE v2 (`src/ae/`)

Consumes `AEDataset` / `AEDictAdapter` / `InMemoryFeatureDataset` with completely independent Real (`label_a == 0`) and AI (`label_a == 1`) models:
- **Pixel CAE (`ConvolutionalAutoencoder`):** 5-stage encoder (`3->32->64->128->192->256`, `256->8`) and 5-stage bilinear resize-conv decoder (`Sigmoid` output), `2,103,779` params per AE.
- **Feature AE (`FeatureAutoencoder`):** Symmetric MLP (`D->256->128->64->128->256->D`) on pooled features from a **frozen pretrained MobileNetV3 backbone** (`mobilenet_v3_large` 960-d or `mobilenet_v3_small` 576-d). *Note: Using MobileNetV3-Large as a frozen feature extractor in the AE pathway is separate from the RGB CNN classification experiments.*
- **Hybrid AE v2 (`FusionClassifier`, `HybridDetectorBundle`):** Combines pixel and feature reconstruction errors/scores via a validation-calibrated classifier (`fusion_cal` partition).

See [`docs/AE_PIPELINE.md`](AE_PIPELINE.md) for full details.

---

## 4. Post-Hoc Late Fusion (`src/fusion/`)

Late fusion operates **only after** independent Forensics, RGB, and AE models have been trained and evaluated on the validation split. It does **not** replace the independent pipelines.

- **Standardized Prediction Contract (`PREDICTION_COLUMNS`):** `sample_idx`, `image_id`, `split`, `label_a`, `label_b`, `generator_name`, `raw_score` (higher = AI-generated, `label_a == 1`).
- **Alignment:** `align_pipeline_predictions` (`src/fusion/predictors.py`) performs strict 1:1 inner join on `sample_idx` and verifies `image_id`, `split`, and `label_a` equality across all three pipelines.
- **Calibration & Combiners (`src/fusion/late_fusion.py`):**
  - `ScoreCalibrator`: `platt` (default), `minmax`, or `none`, fitted strictly on `fusion_cal` (2,700 validation samples).
  - Combiners: `equal_weight` ($[1/3, 1/3, 1/3]$), `learned_weighted` (SLSQP non-negative convex weights summing to 1, minimizing log-loss on `fusion_cal`), `logistic_stacking` (`StandardScaler` + `LogisticRegression` on `fusion_cal`).
  - Threshold selection: Performed strictly on `threshold_sel` (2,700 validation samples).
