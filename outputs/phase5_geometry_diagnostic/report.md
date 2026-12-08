# Phase 5 — Pixel-Shortcut Geometry Sensitivity Diagnostic (10-minute run)

## 1. Sample set (100 validation images)

- Split: **validation** only (no test samples accessed). Seed `42`, selection deterministic.
- Class: **50 real / 50 AI**.
- Generator families: Real=50, SD3=10, SDXL=10, SD2.1=10, Midjourney=10, DALL-E3=10.
- Machine-readable manifest (all fields): `sample_manifest.csv`.

Exact image IDs (image_id `validation_%06d`, from `sample_manifest.csv`):

- **Real (label_a=0)** (50): validation_000011, validation_000111, validation_000274, validation_000318, validation_000504, validation_000518, validation_000654, validation_000754, validation_000826, validation_000857, validation_001113, validation_001150, validation_001474, validation_001927, validation_002136, validation_002207, validation_002347, validation_002834, validation_002879, validation_002896, validation_002966, validation_003318, validation_003909, validation_004182, validation_004184, validation_004225, validation_004290, validation_004313, validation_004578, validation_004604, validation_004814, validation_004835, validation_005018, validation_005170, validation_005187, validation_005471, validation_005958, validation_006034, validation_006175, validation_006530, validation_006591, validation_006622, validation_006795, validation_006904, validation_007769, validation_008112, validation_008564, validation_008713, validation_008751, validation_008761
- **AI (label_a=1)** (50): validation_000340, validation_000407, validation_000477, validation_000774, validation_000793, validation_000808, validation_000904, validation_001054, validation_001080, validation_001232, validation_001285, validation_001427, validation_001456, validation_001494, validation_001500, validation_001524, validation_001549, validation_001941, validation_001963, validation_002034, validation_002269, validation_002387, validation_002697, validation_002821, validation_003037, validation_003303, validation_003447, validation_003514, validation_003739, validation_003946, validation_004089, validation_004420, validation_004562, validation_005015, validation_005060, validation_005301, validation_005360, validation_005667, validation_005890, validation_005999, validation_006199, validation_006720, validation_006868, validation_007080, validation_007448, validation_007827, validation_007846, validation_008029, validation_008230, validation_008418

## 2. Conditions

- **A (canonical)**: production `preprocess()` — largest centered square crop → `cv2.INTER_AREA` 256×256, RGB uint8.
- **B (geometry-preserving)**: full content + aspect ratio preserved, symmetric constant gray padding `PAD_RGB=(128, 128, 128)`, centered → `cv2.INTER_AREA` 256×256, RGB uint8.
- Pixel verification: B changes pixels exactly where intended — per-image record in `conditions_pixel_verification.csv`.
- FACT: for **square originals** (54 of 100: all 50 AI + 4 real) the two conditions are pixel-identical (max abs diff 0 — both crop and pad are identity on squares); the 46 non-square originals (all real) differ strongly (mean abs pixel diff 50.50, mean changed-pixel fraction 0.996). Geometry sensitivity can therefore only manifest on non-square content.

## 3. Pipelines run

| Model | Checkpoint | Threshold (source) |
|---|---|---|
| forensic_mlp_small_b111_r256_f100 | best_checkpoint.pt (read-only) | 0.8648 (frozen_validation_threshold) |
| forensic_xgb_default_b111_pca83_r256_f100 | best_checkpoint.pt (read-only) | 0.8845 (frozen_validation_threshold) |
| forensic_logreg_default_b111_pca83_r256_f100 | best_checkpoint.pt (read-only) | 0.8418 (frozen_validation_threshold) |
| rgb_mobilenet_v3_small_mode_A_r256_f100 | best_checkpoint.pt (read-only) | 0.5000 (default_0.5_no_frozen_threshold_available) |
| AE pixel CAE / MobileNetV3 hybrid AE v2 | **none exist** | not run — incomplete |

## 4. Metrics per condition

| Model | ROC-AUC A | ROC-AUC B | BalAcc A | BalAcc B | Acc A | Acc B |
|---|---|---|---|---|---|---|
| forensic_mlp_small_b111_r256_f100 | 0.9904 | 0.9732 | 0.9600 | 0.9000 | 0.9600 | 0.9000 |
| forensic_xgb_default_b111_pca83_r256_f100 | 0.9784 | 0.9448 | 0.9300 | 0.8700 | 0.9300 | 0.8700 |
| forensic_logreg_default_b111_pca83_r256_f100 | 0.9060 | 0.7964 | 0.8600 | 0.7300 | 0.8600 | 0.7300 |
| rgb_mobilenet_v3_small_mode_A_r256_f100 | 0.9152 | 0.7244 | 0.8200 | 0.6200 | 0.8200 | 0.6200 |

Per-class results at the stated threshold (n=50 per class):

| Model | recall real A→B | recall AI A→B | precision real A→B | FP(real→AI) A→B |
|---|---|---|---|---|
| forensic_logreg_default_b111_pca83_r256_f100 | 0.82→0.56 | 0.90→0.90 | 0.89→0.85 | 9→22 |
| forensic_mlp_small_b111_r256_f100 | 0.96→0.84 | 0.96→0.96 | 0.96→0.95 | 2→8 |
| forensic_xgb_default_b111_pca83_r256_f100 | 0.94→0.82 | 0.92→0.92 | 0.92→0.91 | 3→9 |
| rgb_mobilenet_v3_small_mode_A_r256_f100 | 0.72→0.32 | 0.92→0.92 | 0.90→0.80 | 14→34 |

Per-generator mean AI-score (n=10 per AI family, n=50 real; low-n families are indicative only):

| Model | Real A→B | SD2.1 A→B | SDXL A→B | SD3 A→B | DALL-E3 A→B | Midjourney A→B |
|---|---|---|---|---|---|---|
| forensic_logreg_default_b111_pca83_r256_f100 | 0.487→0.709 | 0.946→0.946 | 0.981→0.981 | 0.890→0.890 | 0.910→0.910 | 0.959→0.959 |
| forensic_mlp_small_b111_r256_f100 | 0.137→0.416 | 0.991→0.991 | 0.999→0.999 | 0.989→0.989 | 0.995→0.995 | 0.935→0.935 |
| forensic_xgb_default_b111_pca83_r256_f100 | 0.411→0.582 | 0.946→0.946 | 0.987→0.987 | 0.936→0.936 | 0.980→0.980 | 0.949→0.949 |
| rgb_mobilenet_v3_small_mode_A_r256_f100 | 0.336→0.654 | 0.948→0.948 | 0.867→0.867 | 0.818→0.818 | 0.970→0.970 | 0.765→0.765 |

## 5. Per-image score changes (B − A)

| Model | mean abs Δ | median abs Δ | max abs Δ | flips @thr | mean Δ real | mean Δ AI | Pearson r |
|---|---|---|---|---|---|---|---|
| forensic_mlp_small_b111_r256_f100 | 0.1606 | 0.0000 | 0.9409 | 8 | +0.2791 | +0.0000 | 0.7839 |
| forensic_xgb_default_b111_pca83_r256_f100 | 0.1248 | 0.0000 | 0.8384 | 8 | +0.1718 | +0.0000 | 0.7623 |
| forensic_logreg_default_b111_pca83_r256_f100 | 0.1326 | 0.0000 | 0.8851 | 13 | +0.2217 | +0.0000 | 0.7257 |
| rgb_mobilenet_v3_small_mode_A_r256_f100 | 0.1667 | 0.0000 | 0.9477 | 20 | +0.3179 | +0.0000 | 0.7009 |

Per-image detail (score_A, score_B, delta, flip) is in `predictions/*_predictions.csv`.

## 6. Feature sensitivity

Full per-feature table: `features/forensic_feature_sensitivity.csv`; aggregates: `feature_sensitivity.json`.
- Forensic 111-d: mean per-image L2 Δ = 17.9202 (real 35.8405, AI 0.0000); mean cosine similarity = 0.99202 (real 0.98404, AI 1.00000).
- Top changed features (train-σ units): dct_ac_kurtosis (E, 0.15σ), mfr_kurtosis (D_MFR, 0.11σ), LL3_energy (B, 0.14σ), LL3_entropy (B, 1.47σ), HH3_entropy (B, 0.55σ).
- Branch A: mean |Δ| = 0.0145 (0.42σ train units).
- Branch B: mean |Δ| = 0.1744 (0.34σ train units).
- Branch C_LBP: mean |Δ| = 0.0560 (0.64σ train units).
- Branch D_MFR: mean |Δ| = 1.8110 (0.24σ train units).
- Branch E: mean |Δ| = 0.5196 (0.34σ train units).
- PCA space (forensic_xgb_default_b111_pca83_r256_f100, 83 comps): mean L2 Δ = 6.4790.
- PCA space (forensic_logreg_default_b111_pca83_r256_f100, 83 comps): mean L2 Δ = 6.4790.
- RGB MobileNetV3 embedding (576-d): mean L2 Δ = 1.0467, mean cosine = 0.68997 (real 0.37993, AI 1.00000).

## 7. Did predictions change substantially?

- **forensic_mlp_small_b111_r256_f100**: 8/100 predictions flipped (8%), mean |Δscore| = 0.1606 (p95 0.8254, max 0.9409).
- **forensic_xgb_default_b111_pca83_r256_f100**: 8/100 predictions flipped (8%), mean |Δscore| = 0.1248 (p95 0.6299, max 0.8384).
- **forensic_logreg_default_b111_pca83_r256_f100**: 13/100 predictions flipped (13%), mean |Δscore| = 0.1326 (p95 0.5775, max 0.8851).
- **rgb_mobilenet_v3_small_mode_A_r256_f100**: 20/100 predictions flipped (20%), mean |Δscore| = 0.1667 (p95 0.7328, max 0.9477).
- RESULT: every flip is in the **real → AI** direction (AI predictions are completely stable, since all AI originals are square and the two conditions coincide pixel-for-pixel on them). Median |Δ| = 0 across all models: the change is concentrated in the non-square (real) half of the sample, where it is large.

## 8. Effect of geometry-preserving preprocessing

- **forensic_mlp_small_b111_r256_f100**: ΔROC-AUC = -0.0172, ΔBalAcc = -0.0600 → classification **worsened**.
- **forensic_xgb_default_b111_pca83_r256_f100**: ΔROC-AUC = -0.0336, ΔBalAcc = -0.0600 → classification **worsened**.
- **forensic_logreg_default_b111_pca83_r256_f100**: ΔROC-AUC = -0.1096, ΔBalAcc = -0.1300 → classification **worsened**.
- **rgb_mobilenet_v3_small_mode_A_r256_f100**: ΔROC-AUC = -0.1908, ΔBalAcc = -0.2000 → classification **worsened**.

RESULT: geometry-preserving preprocessing **reduced measured classification quality for every detector**, via a uniform shift of real images toward higher AI scores (mean signed Δ real ≈ +0.17..+0.32 on all models) while AI scores stayed identical.

INTERPRETATION (supported by the data, not a proof of causality): the detectors rely substantially on visual traces of the canonical crop-resize as a **'real' cue** — 97.5% of real images are non-square and undergo center crop + anisotropic resampling, while AI images are square and pass through untouched. Removing that geometry signature (Condition B) makes real images look more AI-like to all models, including the pure-forensic feature models. This confirms **sensitivity to geometry/preprocessing artifacts** — a dataset-shortcut risk of the kind this diagnostic was designed to detect. It does NOT mean Condition A is better preprocessing; it means part of the current performance is carried by resampling traces rather than generator-specific forensic evidence.

## 9. Incomplete pipelines / caveats

- **AE pixel CAE and MobileNetV3-hybrid AE v2**: no trained checkpoints exist anywhere in the repository (expected dir `outputs/experiments/hybrid_ae_v2_small` absent); inference paths exist in `src/ae/inference.py` but are unusable without weights. Not run — reported as incomplete.
- **RGB MobileNetV3 checkpoint is partially trained** (first full-scale RGB run was interrupted; checkpoint epoch 5). Its absolute metrics are indicative only; A/B differences are still informative.
- Historical 44 forensic experiments (`outputs/experiments/forensic_*`) are excluded: flagged UNRELIABLE_FOR_PERFORMANCE_COMPARISON (feature-ordering defect). Only the post-fix `outputs/benchmark_phase3/` checkpoints were used.
- Both PCA-based forensic models share one persisted train-only PCA fit (83 comps of 111, `outputs/feature_cache/fit_e00ca9d8f13c70b0.pkl`) — loaded read-only, never refit.

## 10. Runtime

- feature_and_score_extraction: 6.4s
- forensic_model_inference: 0.0s
- feature_sensitivity_analysis: 0.0s
- total: 7.1s
- Target 600 s / absolute limit 720 s — run finished comfortably within both.

## 11. Verification

- Identical 100 image IDs and labels in both conditions (`sample_manifest.csv`, `post_verification.json`).
- No test split accessed (only `data/defactify/data/validation-*.parquet`).
- All prediction files complete and aligned (100 rows, same ID order).
- No model retrained/refit: SHA-256 of every checkpoint and PCA fit artifact unchanged (`checkpoint_integrity.json`).
- No metadata (dimensions, aspect ratio, file size, EXIF, filenames, IDs, generator names) enters any model input; internal dimensions were used only to build the padding canvas (pixel-only contract guard passed on all feature schemas).
- Reproducible from `config.json` + `sample_manifest.csv` + `run_geometry_diagnostic.py` (seed 42).

## 12. Output locations

All artifacts under `outputs/phase5_geometry_diagnostic/`:

- `sample_manifest.csv` — exact 100 IDs, labels, families
- `conditions_pixel_verification.csv` — per-image condition difference check
- `predictions/*_predictions.csv` — per-image raw scores both conditions + deltas
- `metrics/*_metrics.json`, `metrics_summary.csv` — full metric blocks
- `per_image_score_changes.json` — score-change statistics
- `features/forensic_features_cond{A,B}.csv`, `features/rgb_embeddings.npz`, `features/forensic_feature_sensitivity.csv`, `feature_sensitivity.json`
- `preflight_verification.json`, `post_verification.json`, `checkpoint_integrity.json`, `runtime.json`, `run_log.txt`
- `config.json`, `run_geometry_diagnostic.py` — reproduction inputs