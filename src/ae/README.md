# Block 2–4 — Autoencoder & Hybrid AE v2 Pipeline (`src/ae/`)

## 1. Overview and Rationale

`src/ae/` implements both the **Pixel-only CAE baseline** and the **Hybrid Pixel + Feature Reconstruction AE Pipeline (AE v2)** for AI-generated image detection on the Defactify dataset:

- **Branch A (Pixel-space reconstruction):** Two independent `ConvolutionalAutoencoder` models (`Real Pixel AE` trained on `label_a == 0`, `AI Pixel AE` trained on `label_a == 1`).
- **Branch B (Feature-space reconstruction):** A frozen Torchvision **MobileNetV3** visual backbone paired with two independent MLP `FeatureAutoencoder` models (`Real Feature AE`, `AI Feature AE`).
- **Fusion Classifier:** A lightweight logistic regression or 1-hidden-layer MLP classifier combining pixel and feature reconstruction errors and log-ratios.

### Why CLIP Was Replaced by MobileNetV3
- The research project investigates the **efficiency-versus-performance trade-off** on resource-constrained hardware (RTX 3050 4 GB Laptop GPU).
- CLIP ViT-B/32 required external `transformers` / `open_clip_torch` dependencies and larger weights that were not installed locally.
- **MobileNetV3-Large** (`MobileNet_V3_Large_Weights.DEFAULT` / `IMAGENET1K_V2`, 960-dim pooled features) is natively available in `torchvision`, lightweight, fast, and requires zero additional dependencies.
- **MobileNetV3-Small** (`MobileNet_V3_Small_Weights.DEFAULT` / `IMAGENET1K_V1`, 576-dim pooled features) is supported as an optional lightweight ablation with identical dataset, split, feature-AE, and fusion methodology.

*Note: No Android deployment suitability is claimed without separate device-level optimization and benchmarking.*

---

## 2. Module Architecture

| File | Block | Responsibility |
|---|---|---|
| `src/ae/dataset.py` | Block 2 | `AEDataset`, `RealAEDataset`, `AIAEDataset`, `AEDictAdapter` (reads Block 1 `data/processed/train/` and `data/defactify/data/` with zero RGB duplication; supports `allowed_sample_idxs`) |
| `src/ae/loader.py` | Block 2 | PyTorch `DataLoader` factories |
| `src/ae/feature_extractor.py` | Block 2/3 | Frozen `MobileNetV3FeatureExtractor` (`mobilenet_v3_large` 960-d default, `mobilenet_v3_small` 576-d optional, official `weights.transforms()`) |
| `src/ae/feature_dataset.py` | Block 2 | `InMemoryFeatureDataset`, resumable versioned compact feature cache (`extract_features_from_dataset`, `save_feature_cache`, `load_feature_cache`) |
| `src/ae/model.py` | Block 3 | `CAEConfig`, `ConvolutionalAutoencoder` (`[B, 3, 256, 256] -> [B, 256, 8, 8] -> [B, 3, 256, 256]`) |
| `src/ae/trainer.py` | Block 3 | `AETrainConfig`, `AETrainer` (AMP, grad clipping, NaN checks, `optimizer_steps`/`samples_seen`, RNG state persistence) |
| `src/ae/feature_model.py` | Block 3 | `FeatureAEConfig`, `FeatureAutoencoder` (`D -> 256 -> 128 -> 64 -> 128 -> 256 -> D` MLP AE, `D` derived dynamically) |
| `src/ae/feature_trainer.py` | Block 3 | `FeatureTrainConfig`, `FeatureAETrainer` |
| `src/ae/inference.py` | Block 3 | `DualAEInference`, `FeatureDualAEInference`, `HybridAEInference`, per-sample MSE & log-ratio scoring |
| `src/ae/fusion.py` | Block 3/4 | `FusionClassifier` (`all_6`, `log_errors_4`, `scores_2`), `split_validation_three_way`, `transform_fusion_features` |
| `src/ae/evaluation.py` | Block 4 | Validation-only threshold selection, frozen-threshold test metrics, per-generator reporting, ablation summary, plots |
| `src/ae/robustness.py` | Block 4 | Evaluation-time JPEG, resize, Gaussian blur, and Gaussian noise perturbations |
| `src/ae/benchmark.py` | Block 4 | Model parameters, MACs/FLOPs, latency (mean/median), and GPU/CPU memory benchmarking |
| `src/ae/run_pipeline.py` | Block 3/4 | CLI/orchestrator supporting `--mode pixel`, `--mode feature`, `--mode hybrid` |

---

## 3. Feature Dimensions & Official Preprocessing

- **MobileNetV3-Large (default):** `MobileNet_V3_Large_Weights.IMAGENET1K_V2`
  - Output shape: `[B, 960]` (`avgpool(features(x)).flatten(1)`), `l2_normalize=False` (raw pooled features).
  - Official transform: `resize_size=[232]`, `crop_size=[224]`, `BILINEAR`, `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- **MobileNetV3-Small (optional ablation):** `MobileNet_V3_Small_Weights.IMAGENET1K_V1`
  - Output shape: `[B, 576]`, `l2_normalize=False`.
  - Official transform: `resize_size=[256]`, `crop_size=[224]`, `BILINEAR`, `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.

### Complete Detector Bundle & Efficiency Summary (`benchmark.py`, fresh-process CUDA + CPU)
- **HybridDetectorBundle (`hybrid_detector_bundle.pt`):** Serializes all 4 AEs, `extractor_config`, `fusion_classifier`, `threshold`, `epsilon`, and `preprocessing_version` (`20.49 MB` for Hybrid-Large, `18.98 MB` for Hybrid-Small).
- **Total Parameters:** Pixel-only `4,207,558`; Feature-Large `4,125,744` (`1,153,792` trainable); Hybrid-Large `8,333,309` (`5,361,357` trainable); Hybrid-Small `5,894,381` (`4,967,373` trainable).
- **RTX 3050 Laptop GPU (`bs=8`, AMP):** Hybrid-Large `3.245 ms/img` (`308.16 img/s`, peak alloc `194.10 MB`); Hybrid-Small `3.090 ms/img` (`323.64 img/s`, peak alloc `184.71 MB`).
- **CPU (`bs=1`, 10 threads, `float32`):** Hybrid-Large `39.299 ms/img` (`25.45 img/s`); Hybrid-Small `31.942 ms/img` (`31.31 img/s`).

---

## 4. Resumable Feature Caching

`extract_features_from_dataset(..., cache_path=...)`:
- Caches **only** compact pooled `[N, D]` feature vectors and metadata (`sample_idxs`, `image_ids`, `labels`, `split`, `preprocessing_version`, `backbone_name`, `weights_id`, `feature_dim`, `preprocessing_config`, `extractor_version`, `l2_normalize`).
- Writes incremental `.partial.pt` checkpoints every `checkpoint_every_batches` batches to support resuming interrupted extraction.
- Strictly validates split, dimensions, sample count, backbone, weights, and preprocessing metadata before reuse, rejecting incompatible caches.

---

## 5. Experimental Integrity — 3-Way Disjoint Validation Split

The 9,000-sample validation split is partitioned via `split_validation_three_way` into three strictly disjoint stratified sets:
1. `ae_val` (40% = 3,600): AE early stopping & best checkpoint selection ONLY.
2. `fusion_cal` (30% = 2,700): Fusion classifier & scaler fitting ONLY.
3. `threshold_sel` (30% = 2,700): Untouched partition for final threshold selection ONLY.

Test (`45,000` samples) remains completely untouched until final evaluation with the frozen threshold.

---

## 6. Known Limitations & Status

- **Implemented & Tested:** Pixel-only, MobileNetV3-Large/Small Feature-only, Hybrid AE v2, resumable feature cache, 3-way disjoint validation split, fusion ablations (`all_6`, `log_errors_4`, `scores_2`), and real MobileNetV3 hardware benchmarks.
- **Not Yet Executed:** Full-scale 42,000-image training and full 45,000-image test evaluation have **not** been run.
- **Generator Overlap:** Defactify `train`, `validation`, and `test` splits share the same 5 AI generator families (`1..5`); standard split evaluation does not measure unseen-generator generalization.
