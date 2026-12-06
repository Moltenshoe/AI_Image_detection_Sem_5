# Autoencoder (AE) Pipeline — Architecture and Implementation Specification

**Modules:** [`src/ae/`](../src/ae/)  
**Status:** Implemented and unit-tested (`src/ae/tests/`); full-scale 42,000-image training and 45,000-image test evaluation have **not** yet been executed.

---

## 1. Research Motivation

The Autoencoder (AE) pathway tests whether **class-specific reconstruction error** provides a useful detection signal that is independent of both handcrafted forensic features and supervised RGB classifiers:

- **Real AE** is trained exclusively on real training images (`label_a == 0`; 7,000 samples in `train`).
- **AI AE** is trained exclusively on AI-generated training images (`label_a == 1`; 35,000 samples in `train`).
- At evaluation time, **both models are evaluated on the exact same unfiltered images** (`class_filter=None`).
- Their reconstruction errors (`error_real` and `error_ai`) are compared via a log-ratio score: if the AI AE reconstructs an image with lower error than the Real AE, the score is positive, providing evidence that the image is AI-generated.

The codebase (`src/ae/`) implements three AE experiment modes registered in `src/experiments/registry.py`:
1. **`pixel`** (`ae_pixel_only`): Dual Pixel Convolutional Autoencoder (CAE) baseline.
2. **`feature`** (`ae_feature_small`, `ae_feature_large`): Dual Feature Autoencoder operating on pooled embeddings from a frozen pretrained MobileNetV3 backbone.
3. **`hybrid`** (`hybrid_ae_v2_small`, `hybrid_ae_v2_large`): Hybrid AE v2 combining Pixel CAE + Feature AE via a validation-calibrated `FusionClassifier` (`HybridDetectorBundle`).

---

## 2. Dual-AE Architecture Diagram

```mermaid
flowchart TD
    B1["Block 1 Canonical RGB Images<br/>train: data/processed/train/<br/>val/test: data/defactify/data/ (on-demand)"]

    B1 -->|"class_filter='real' (label_a == 0)"| D_REAL["RealAEDataset / AEDictAdapter"]
    B1 -->|"class_filter='ai' (label_a == 1)"| D_AI["AIAEDataset / AEDictAdapter"]
    B1 -->|"class_filter=None (shared eval)"| D_EVAL["AEDataset / AEDictAdapter"]

    subgraph PIXEL["Branch A: Pixel Convolutional Autoencoder (CAE)"]
        direction LR
        P_REAL["Real Pixel CAE<br/>3->32->64->128->192->256<br/>Bottleneck: [B, 256, 8, 8]<br/>2,103,779 params"]
        P_AI["AI Pixel CAE<br/>3->32->64->128->192->256<br/>Bottleneck: [B, 256, 8, 8]<br/>2,103,779 params"]
    end

    subgraph FEAT["Branch B: Frozen MobileNetV3 + Feature Autoencoder"]
        direction TB
        BB["Frozen MobileNetV3FeatureExtractor<br/>mobilenet_v3_large (960-d) or small (576-d)<br/>eval(), requires_grad=False"]
        CACHE["Feature Cache (outputs/ae_feature_cache/)<br/>Compact [N, D] vectors + metadata"]
        F_REAL["Real Feature AE<br/>D->256->128->64->128->256->D"]
        F_AI["AI Feature AE<br/>D->256->128->64->128->256->D"]
        BB --> CACHE
        CACHE --> F_REAL
        CACHE --> F_AI
    end

    D_REAL --> P_REAL
    D_AI --> P_AI
    D_REAL --> BB
    D_AI --> BB

    D_EVAL --> P_REAL
    D_EVAL --> P_AI
    D_EVAL --> BB

    P_REAL -->|"error_pixel_real"| SCORE_P["Pixel Score<br/>log(e_real+eps) - log(e_ai+eps)"]
    P_AI -->|"error_pixel_ai"| SCORE_P
    F_REAL -->|"error_feature_real"| SCORE_F["Feature Score<br/>log(e_fr+eps) - log(e_fa+eps)"]
    F_AI -->|"error_feature_ai"| SCORE_F

    SCORE_P -->|"Hybrid Mode (6 features)"| HYB["FusionClassifier (fusion_cal only)<br/>P(AI | features) -> score_hybrid"]
    SCORE_F -->|"Hybrid Mode (6 features)"| HYB

    SCORE_P -->|"PREDICTION_COLUMNS (raw_score)"| FUSION["Unified Late Fusion / Block 4"]
    SCORE_F -->|"PREDICTION_COLUMNS (raw_score)"| FUSION
    HYB -->|"PREDICTION_COLUMNS (raw_score)"| FUSION
```

---

## 3. Block 2 Data Interface (`src/ae/dataset.py`, `src/ae/loader.py`)

- **Zero Image Duplication:** `AEDataset`, `RealAEDataset`, `AIAEDataset`, and `AEDictAdapter` read directly from Block 1 materialized training Parquet (`data/processed/train/`) and on-demand raw Defactify Parquet (`data/defactify/data/`) for `validation` and `test` (using `src.data.preprocessing.preprocess`). No duplicate image dataset is created.
- **Identity Preservation:** Preserves `sample_idx` and deterministic split-scoped `image_id` (`train_XXXXXX`, `validation_XXXXXX`, `test_XXXXXX`) even when `class_filter` is active.
- **Partition Support:** Accepts `allowed_sample_idxs` to enforce the 3-way disjoint validation split.
- **Multiprocessing Safety:** Lazily opens `pyarrow.ParquetFile` handles and clears C++ handles in `__getstate__`/`__setstate__`.

---

## 4. Pixel Convolutional Autoencoder (`src/ae/model.py`)

Implemented by `ConvolutionalAutoencoder` and `CAEConfig`:

- **Input:** `[B, 3, 256, 256]` float32 RGB tensor in `[0, 1]`.
- **Encoder (5 downsampling stages, no skip connections):**
  - Channel progression: `3 -> 32 -> 64 -> 128 -> 192 -> 256`.
  - Spatial progression: `256 -> 128 -> 64 -> 32 -> 16 -> 8`.
  - Each stage: `Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)` -> `GroupNorm(num_groups=_choose_num_groups(out_ch, max_groups=8), num_channels=out_ch)` -> `SiLU(inplace=True)`.
  - Bottleneck shape: `[B, 256, 8, 8]`.
- **Decoder (5 resize-convolution stages):**
  - Channel progression: `256 -> 192 -> 128 -> 64 -> 32 -> 3`.
  - Spatial progression: `8 -> 16 -> 32 -> 64 -> 128 -> 256`.
  - Each stage: `Upsample(scale_factor=2, mode="bilinear", align_corners=False)` -> `Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=is_last)`.
  - Intermediate stages (`256 -> 192 -> 128 -> 64 -> 32`): `GroupNorm` + `SiLU(inplace=True)`.
  - Final stage (`32 -> 3`): `bias=True` + `Sigmoid()` output activation (outputs in `[0, 1]`).
- **Reconstruction Loss:** `nn.MSELoss()`.
- **Trainable Parameters:** **2,103,779** per `ConvolutionalAutoencoder` instance (**4,207,558** for the Real + AI Pixel CAE pair).

---

## 5. Feature-Based Autoencoder (`src/ae/feature_extractor.py`, `src/ae/feature_model.py`, `src/ae/feature_dataset.py`)

The AE pipeline includes a separate feature-space reconstruction branch using a **frozen pretrained Torchvision MobileNetV3 backbone** (`MobileNetV3FeatureExtractor`). This is distinct from the supervised RGB CNN classification experiments in `src/training/models.py`.

- **Backbone & Weights:**
  - `mobilenet_v3_large` (default): `MobileNet_V3_Large_Weights.DEFAULT` (`IMAGENET1K_V2`), **960-dim** pooled features (`avgpool(features(x)).flatten(1)`). Official `weights.transforms()`: `resize_size=[232]`, `crop_size=[224]`, `BILINEAR`, ImageNet mean/std.
  - `mobilenet_v3_small` (optional): `MobileNet_V3_Small_Weights.DEFAULT` (`IMAGENET1K_V1`), **576-dim** pooled features. Official `weights.transforms()`: `resize_size=[256]`, `crop_size=[224]`, `BILINEAR`, ImageNet mean/std.
- **Frozen Guarantee:** All backbone parameters have `requires_grad=False`, `eval()` is permanently enforced (including overriding `train()`), and extraction runs under `@torch.no_grad()`.
- **Feature Preprocessing:** `l2_normalize=False` by default (raw pooled float32 vectors).
- **Feature AE Architecture (`FeatureAutoencoder`):**
  - Symmetric MLP: `D -> 256 -> 128 -> 64` (encoder) and `64 -> 128 -> 256 -> D` (decoder), where `D` is derived dynamically (`960` or `576`).
  - Hidden layers: `Linear` -> `LayerNorm` -> `SiLU(inplace=True)` (optional `Dropout`, default `0.0`).
  - Output layer: `Linear(256, D)` with no normalization or activation.
  - Trainable parameters: **576,896** per Feature AE for `D=960` (**1,153,792** per pair); **379,904** per Feature AE for `D=576` (**759,808** per pair).
- **Reconstruction Objective:** `nn.MSELoss()` on `[B, D]` feature vectors.
- **Feature Caching (`src/ae/feature_dataset.py`):**
  - `extract_features_from_dataset` caches only compact `[N, D]` pooled vectors and metadata (`sample_idxs`, `image_ids`, `labels`, `split`, `preprocessing_version`, `backbone_name`, `weights_id`, `feature_dim`, `preprocessing_config`, `extractor_version`, `l2_normalize`) under `outputs/ae_feature_cache/`.
  - Supports incremental `.partial.pt` checkpoints and strict metadata compatibility validation before reuse.

---

## 6. Independent Training (`src/ae/trainer.py`, `src/ae/feature_trainer.py`, `src/ae/train_run.py`)

Real AE and AI AE are trained completely independently with separate:
- Model parameters and class-filtered training datasets (`label_a == 0` vs `label_a == 1`, enforced at runtime by `_validate_class_purity`).
- Optimizers, learning-rate schedulers, and AMP `GradScaler` instances.
- Validation procedures (class-matched subsets of the `ae_val` partition).
- Checkpoints (`real_ae_best.pt` / `real_ae_last.pt` vs `ai_ae_best.pt` / `ai_ae_last.pt`; `real_feature_ae_best.pt` vs `ai_feature_ae_best.pt`).
- Early-stopping states and training histories.

### Hyperparameters (from `AETrainConfig`, `FeatureTrainConfig`, and `src/ae/train_run.py`)

| Setting | Pixel CAE (`AETrainConfig`) | Feature AE (`FeatureTrainConfig`) |
|---|---|---|
| Optimizer | `AdamW` | `AdamW` |
| Learning rate | `1e-3` | `1e-3` |
| Weight decay | `1e-5` | `1e-4` |
| Loss function | `nn.MSELoss()` | `nn.MSELoss()` |
| Scheduler | `ReduceLROnPlateau` (`factor=0.5`, `patience=4`, `min_lr=1e-6`) | `ReduceLROnPlateau` (`factor=0.5`, `patience=4`, `min_lr=1e-6`) |
| Batch size | `8` (`MAX_PIXEL_BATCH_SIZE=16` in `train_run.py`) | `64` (`MAX_FEATURE_BATCH_SIZE=128` in `train_run.py`) |
| Max epochs | `100` | `100` |
| Early stopping patience | `10` | `10` |
| Gradient clipping | `1.0` | `1.0` |
| AMP (CUDA) | `True` (`use_amp=True`) | N/A (1D float32 MLP) |
| Seed | `42` | `42` |

### 3-Way Disjoint Validation Partition (`split_validation_three_way`)

To prevent overfitting during AE selection, hybrid fusion fitting, and threshold selection, the 9,000-sample `validation` split is partitioned into three strictly disjoint stratified sets:
1. **`ae_val` (40% = 3,600 samples):** AE early stopping and best checkpoint selection only.
2. **`fusion_cal` (30% = 2,700 samples):** Hybrid AE `FusionClassifier` and `StandardScaler` fitting only.
3. **`threshold_sel` (30% = 2,700 samples):** Untouched validation partition for final threshold selection only.

---

## 7. Reconstruction Scoring & Threshold Selection (`src/ae/inference.py`, `src/ae/evaluation.py`)

- **Per-Image Pixel MSE:** $\text{error}_{\text{real}} = \frac{1}{C H W} \sum (x - \hat{x}_{\text{real}})^2$, $\text{error}_{\text{ai}} = \frac{1}{C H W} \sum (x - \hat{x}_{\text{ai}})^2$.
- **Per-Sample Feature MSE:** $\text{error}_{\text{feature}} = \frac{1}{D} \sum (f - \hat{f})^2$.
- **Decision Score Formula:**
  $$
  \text{score} = \log(\text{error}_{\text{real}} + \epsilon) - \log(\text{error}_{\text{ai}} + \epsilon), \quad \epsilon = 10^{-8}
  $$
- **Score Convention:**
  - **Positive score (`score > 0`):** `error_real > error_ai` — the AI AE reconstructs the sample with lower error than the Real AE, indicating AI-generated (`label_a == 1`).
  - **Negative score (`score < 0`):** `error_real < error_ai` — the Real AE reconstructs better, indicating real (`label_a == 0`).
  - Higher scores consistently correspond to `label_a == 1` across pixel, feature, and hybrid modes.
- **Threshold Selection (`select_validation_threshold`):** Selects the threshold strictly on the validation `threshold_sel` partition maximizing `balanced_accuracy` (default) or `youden_j`. **Test data is never used for threshold selection.**

---

## 8. AE Evaluation (`src/ae/evaluation.py`, `src/ae/test_run.py`)

- Both Real AE and AI AE are evaluated on identical unfiltered samples (`AEDictAdapter(split="test", class_filter=None)`).
- `src/ae/test_run.py` loads frozen checkpoints (or `hybrid_detector_bundle.pt` in hybrid mode) and the frozen threshold from `validation_results.json`, runs inference on `test`, and writes Block 4 outputs to `outputs/evaluation/ae/<experiment_id>/`.
- Outputs include standard Block 4 artifacts (`metrics.json`, `predictions.parquet`, `per_generator_metrics.csv`, ROC/PR/confusion/score plots, `report.md`), per-class reconstruction error statistics (`ae_reconstruction_error_stats`), and optional residual visualizations (`save_selected_residual_visualizations`, up to `max_per_class=4` per class for pixel and hybrid modes).

---

## 9. AE and Fusion Relationship (`src/ae/fusion.py`, `src/fusion/predictors.py`)

1. **Internal Hybrid AE v2 Fusion (`src/ae/fusion.py`):**
   - `FusionClassifier` (`logistic` or `mlp`, fitted on `fusion_cal`) combines 6 AE-derived features (`all_6`: `log(error_pixel_real + eps)`, `log(error_pixel_ai + eps)`, `score_pixel`, `log(error_feature_real + eps)`, `log(error_feature_ai + eps)`, `score_feature`; or subsets `log_errors_4`, `scores_2`) and outputs `score_hybrid` $= P(\text{AI} \mid \text{features}) \in [0, 1]$.
   - `HybridDetectorBundle` (`hybrid_detector_bundle.pt`) packages all 4 AEs, `extractor_config`, `fusion_classifier`, `threshold`, `epsilon`, and `preprocessing_version`.
2. **Cross-Pipeline Unified Late Fusion (`src/fusion/`):**
   - The AE pipeline exports standardized predictions matching `PREDICTION_COLUMNS`:
     `sample_idx`, `image_id`, `split`, `label_a`, `label_b`, `generator_name`, `raw_score`.
   - `raw_score` is `score` (pixel mode), `score_feature` (feature mode), or `score_hybrid` (hybrid mode via `predict_ae_bundle`).
   - `align_pipeline_predictions` joins `score_forensic`, `score_rgb`, and `score_ae` 1:1 by `sample_idx` (verifying `image_id`, `split`, and `label_a` alignment) for `UnifiedLateFusionEnsemble`.
