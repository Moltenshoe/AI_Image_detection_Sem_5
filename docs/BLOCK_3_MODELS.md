# Block 3 — Models

## Status

**Implemented across all three independent pipelines (`src/training/`, `src/forensics/train_run.py`, `src/rgb/train_run.py`, `src/ae/train_run.py`) plus post-hoc late fusion (`src/fusion/`).**

### Execution Status Summary
- **Forensic models:** All **75/75** registered forensic experiments completed validation training, and **75/75** evaluated on the full 45,000-image test split with frozen thresholds (`outputs/experiments/`, `outputs/phase7_test_evaluation_v1/`).
- **RGB models:** **Training not started for the redesigned matrix.** The active registry is the 11-configuration `rgb_v2_*` matrix (DEC-017: RGB-only 3ch and RGB+PiD 6ch, Lab removed from active paths); implementation and lightweight verification are complete. Historical runs (`rgb_mobilenet_v3_small_mode_A_r256_f100` completed Mode A; partial Lab-dependent Mode B) are preserved but are **not** results of the redesigned pipeline and must not be resumed.
- **AE / Hybrid AE v2 models:** **Not executed at full scale** (verified via unit/smoke tests only).
- **Unified Late Fusion:** **Not executed at full scale** (verified via unit tests only; requires completed individual pipeline models).

---

## Purpose

Block 3 consumes the Block 2 outputs/interfaces independently without modifying preprocessing or feature definitions:

```text
Block 2 Forensics (data/forensic_dataset/ & ForensicDataset) ──> Forensic Models
Block 2 RGB (RGBSplitDataset: RGB / RGB+PiD)                  ──> RGB CNN Models
Block 2 AE Interface (AEDataset / InMemoryFeatureDataset)     ──> Dual AE & Hybrid AE v2
                                                                        │
                                                                        ▼
                                                      Post-Hoc Late Fusion (src/fusion/)
```

---

## 1. Forensic Models (`src/training/models.py`, `src/forensics/train_run.py`)

Registered in `src/experiments/registry.py` (**75 forensic experiments** across model baselines, feature budgets, training fractions, branch ablations and PCA variants):
- **Legacy LightGBM (`LightGBMClassifierWrapper`):** historical `small`/`large` configurations remain supported for checkpoint loading; LightGBM is not in the active 75-experiment registry.
- **XGBoost (`XGBoostClassifierWrapper`):** `default` (`n_estimators=300`, `max_depth=6`, `lr=0.05`, `max_bin=256`).
- **CatBoost (`CatBoostClassifierWrapper`):** `default` (`iterations=500`, `depth=6`, `lr=0.05`).
- **Logistic Regression (`LogisticRegressionWrapper`):** `default` (`StandardScaler` + `LogisticRegression` with `c_grid=[0.01, 0.1, 1.0, 10.0]`).
- **TinyMLP (`TinyMLP`):** `small` (`hidden_dims=[64, 32]`, `dropout=0.2`, 9,473 params) and `large` (`hidden_dims=[256, 128, 64]`, `dropout=0.2`, 70,785 params), with train-only standardization buffers (`feature_mean`, `feature_std`), `BatchNorm1d`, `ReLU`, `AdamW`, `max_epochs=40`, `batch_size=128`.

**Execution status:** all **75/75** registered forensic experiments completed validation training. The leading three were also audited on the full test split: MLP-small (test ROC-AUC 0.9616, balanced accuracy 0.8977), MLP-large (0.9609, 0.8902) and XGBoost-PCA83 (0.9496, 0.8737). Phase 9 found no strong optimisation overfitting for MLP-small, mild post-epoch-28 overfitting for MLP-large (mitigated by the best-loss checkpoint), and no validation-loss overfitting for XGBoost-PCA83 (early stopping never triggered); see [`PHASE9_REPORT.md`](../outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md).

---

## 2. RGB CNN Models (`src/training/models.py`, `src/rgb/train_run.py`)

Consume `RGBSplitDataset` using active inputs `rgb` (3ch) or `rgb_pid` (6ch, RGB followed by PiD), resolutions `{128, 192, 224, 256}`, and registered training fractions `{0.1, 0.25, 0.5, 1.0}`. The registry contains exactly 11 RGB configurations in four comparison groups: two baselines (RGB-only vs RGB+PiD at 256px/100%), three backbone variants (MobileNetV3-Large, ShuffleNetV2-Small/Large vs the RGB+PiD baseline), three resolution variants (128/192/224px vs the shared 256px baseline), and three training-fraction variants (10/25/50% vs the shared 100% baseline).
- **MobileNetV3-Small (`MobileNetV3Classifier`, `variant="small"`):** `pretrained=False`, `dropout=0.2`; RGB-only is 3-channel. RGB+PiD expands the first convolution to six channels, preserving RGB weights and zero-initializing added PiD weights.
- **MobileNetV3-Large (`MobileNetV3Classifier`, `variant="large"`):** RGB+PiD backbone variant only; its six-channel stem follows the same pretrained-weight-preserving/zero-PiD initialization contract.
- **ShuffleNetV2 (`ShuffleNetV2Classifier`):** `small` (`shufflenet_v2_x0_5`) and `large` (`shufflenet_v2_x1_5`), `pretrained=False`; RGB+PiD stems are adapted to six channels.
- **Optimizer / Schedule (from `registry.py`):** `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=4`, `min_lr=1e-6`), `max_epochs=20`, `batch_size=32` in registry (`INITIAL_BATCH_SIZE=16` in `src/rgb/train_run.py` for 4 GB VRAM safety).

### Active input and cache constraints
- The registry currently defines exactly **11 RGB configurations** and **5 unchanged AE/hybrid configurations**. No active RGB configuration uses Lab.
- PiD is computed after canonical RGB is resized to the target resolution. Optional cache construction is restricted to deduplicated train/validation and requires manifest, identity, label, checksum, atomicity, bounded-memory, and 5 GiB reserve checks. Cache absence uses exact on-the-fly PiD; stale/corrupt configured caches are rejected.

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
