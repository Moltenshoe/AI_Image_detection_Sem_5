# Experimental Protocol

## 1. Research Factors

The experimental matrix in `src/experiments/registry.py` organizes controlled comparisons across:

### Factor 1 — Data Budget (`train_fraction`)
Supported stratified training fractions (`SUPPORTED_TRAIN_FRACTIONS` in `src/data/split_dataset.py`):
```text
0.1 (10%) / 0.25 (25%) / 0.5 (50%) / 0.75 (75%) / 1.0 (100%)
```
*(The dataset API supports these values. In the active forensic registry, f50/f75 are used in the fraction group and f100 in the other groups; f10/f25 are not currently registered. RGB registry fractions include 10%, 25%, 50%, and 100%.)*

### Factor 2 — Feature / Input Representation Budget
- **Forensic budgets:** `111 / 64 / 32 / 16 / 8` (mRMR train-only selection) + branch ablations (`A, B, C_LBP, D_MFR, E, AB, ABE, ABCD`).
- **RGB inputs:** `rgb` (3ch RGB) and `rgb_pid` (6ch RGB followed by PiD). Historical Lab modules are inactive and rejected by active dataset/model input contracts.
- **RGB resolutions:** `128 / 192 / 224 / 256` (`SUPPORTED_RESOLUTIONS`). PiD is computed after the canonical RGB has been resized to the target resolution. Optional PiD cache is train/validation only and guarded by a 5 GiB free-space reserve.
- **AE modes:** `pixel` (Pixel CAE), `feature` (Feature AE on frozen MobileNetV3-Small/Large), `hybrid` (Hybrid AE v2).

### Factor 3 — Model Type
- **Forensics:** the active registry uses XGBoost, CatBoost, Logistic Regression, and TinyMLP (`small`, `large`); the LightGBM wrapper remains for historical checkpoint compatibility only.
- **RGB:** the exact 11-configuration matrix in `src/experiments/registry.py`: RGB-only and RGB+PiD MobileNetV3-Small baselines; three RGB+PiD backbone variants (MobileNetV3-Large and ShuffleNetV2 small/large); three resolution variants; three training-fraction variants. The 100%/256px reference is shared across ablations.
- **AE:** Dual Pixel CAE, Dual Feature AE, Hybrid AE v2.
- **Late Fusion:** Equal-weight, Learned non-negative weighted, Logistic stacking.

---

## 2. Evaluation Dimensions

- Detection metrics: ROC-AUC, PR-AUC, balanced accuracy, precision, recall, F1, TPR@1%FPR, TPR@5%FPR, FPR(real), FNR(AI).
- Per-generator metrics (`Label_B`: Real, SD2.1, SDXL, SD3, DALL-E3, Midjourney).
- Efficiency metrics: feature count, parameter count, model size, latency, RAM/RSS, CUDA VRAM.

---

## 3. Leakage Controls & Split Protocol

- **Image-Only Detector Inputs:** `Label_B`, `generator_name`, `Caption`, file paths, and split names never enter detector inputs.
- **Train-Only Fitting:** Feature selection (mRMR), feature standardization (`TinyMLP`, `LogisticRegression`), and AE training (`Real AE` on `label_a==0`, `AI AE` on `label_a==1`) use `train` only.
- **3-Way Disjoint Validation Partition:**
  - `ae_val` (40% = 3,600): AE early stopping & checkpoint selection.
  - `fusion_cal` (30% = 2,700): Score calibration & fusion fitting.
  - `threshold_sel` (30% = 2,700): Frozen threshold selection.
- **Untouched Test Split:** `test` (45,000 samples) is never used for training, feature selection, calibration, or threshold selection.

---

## 4. Reproducibility

Every experiment directory (`outputs/experiments/<experiment_id>/`) records `config.json` (with `feature_cache_key` and `checkpoint_compatibility_key`), `experiment_metadata.json`, `training_history.json`, `validation_results.json`, `validation_predictions.parquet`, and `train.log`.

### RGB redesign policy (DEC-017)
- Original data and official split definitions are unchanged; model development uses the deduplicated train/validation manifests (`defactify_v1_deduplicated_split_v1`) without renumbering sample IDs.
- Historical checkpoints and results predate the RGB redesign and must not be reported as results of the `rgb_v2_*` matrix; the partial Lab-dependent Mode B run must not be resumed.
- Redesigned experiments use new `rgb_v2_*` output identifiers, so historical outputs cannot be overwritten.
- Test data remains untouched until the evaluation stage. Training has not yet started for the redesigned matrix.
