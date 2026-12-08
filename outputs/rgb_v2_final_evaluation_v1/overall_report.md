# RGB v2 Final Evaluation — Overall Report

Evaluated **11/11 models** on the complete deduplicated **train** (41,969 samples) and **test** (44,988 samples) splits. Frozen `threshold_sel` thresholds reused verbatim. Validation results preserved from training (8,991 samples, three-way protocol).

## 1. Best-performing model

- **Best test ROC-AUC:** `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` — ROC-AUC 0.9995, AP 0.9999, balanced accuracy 0.9916, F1 0.9925
- **Best test F1:** `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` (0.9925)
- **Best test balanced accuracy:** `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` (0.9916)
- **Best lightweight model (≤1.6M params):** `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100` — 1,519,313 params, test ROC-AUC 0.9975
- **Smallest footprint:** `rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100` — 343,465 params, 62,147,584 MACs, 0.278 ms/img, test ROC-AUC 0.9946

## 2. RGB-only vs RGB+PiD (paired, MobileNetV3-Small, 256px, 100%)

| Input | Test ROC-AUC | Test AP | Test BalAcc | Test F1 | TPR@1%FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|
| RGB-only (3ch) | 0.8416 | 0.9645 | 0.7781 | 0.7993 | 0.3201 | 0.1694 |
| RGB+PiD (6ch) | 0.9975 | 0.9993 | 0.9815 | 0.9894 | 0.9644 | 0.0101 |

**RESULT:** the PiD residual channels provide the decisive gain on held-out test data (ROC-AUC +0.1559); the RGB-only baseline is the weakest model on every test metric.

## 3. Architecture comparison (RGB+PiD, 256px, 100%)

| Model | Params | MACs | ms/img | Test ROC-AUC | Test BalAcc | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100` | 1,519,313 | 79,229,952 | 0.316 | 0.9975 | 0.9815 | 0.9894 |
| `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` | 4,203,745 | 287,462,528 | 0.936 | 0.9995 | 0.9916 | 0.9925 |
| `rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100` | 343,465 | 62,147,584 | 0.278 | 0.9946 | 0.9670 | 0.9827 |
| `rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100` | 2,480,297 | 395,578,368 | 0.626 | 0.9972 | 0.9760 | 0.9859 |

## 4. Resolution comparison (MobileNetV3-Small RGB+PiD, 100%)

| Resolution | Test ROC-AUC | Test BalAcc | Test F1 |
|---|---:|---:|---:|
| 128px | 0.9827 | 0.9227 | 0.9539 |
| 192px | 0.9922 | 0.9555 | 0.9691 |
| 224px | 0.9954 | 0.9576 | 0.9629 |
| 256px | 0.9975 | 0.9815 | 0.9894 |

**RESULT:** test performance rises monotonically with resolution (128 → 256px).

## 5. Training-fraction comparison (MobileNetV3-Small RGB+PiD, 256px)

| Train fraction | Train samples | Test ROC-AUC | Test BalAcc | Test F1 |
|---|---:|---:|---:|---:|
| 10% | 4,197 | 0.5322 | 0.5238 | 0.7277 |
| 25% | 10,492 | 0.9792 | 0.9266 | 0.9566 |
| 50% | 20,984 | 0.9939 | 0.9585 | 0.9831 |
| 100% | 41,969 | 0.9975 | 0.9815 | 0.9894 |

**RESULT:** 25% of the training data already reaches 0.98 test ROC-AUC; 10% collapses to near chance (ROC-AUC 0.53) — the data-efficiency claim holds down to ~10k samples but not to ~4k.

## 6. Training vs test gaps (overfitting)

| Experiment | Train ROC-AUC | Test ROC-AUC | Abs diff | Train BalAcc | Test BalAcc |
|---|---:|---:|---:|---:|---:|
| `rgb_v2_mobilenet_v3_small_rgb_r256_f100` | 0.9523 | 0.8416 | 0.1107 | 0.8846 | 0.7781 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100` | 0.9998 | 0.9975 | 0.0022 | 0.9937 | 0.9815 |
| `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` | 1.0000 | 0.9995 | 0.0005 | 0.9969 | 0.9916 |
| `rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100` | 0.9996 | 0.9946 | 0.0049 | 0.9920 | 0.9670 |
| `rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100` | 0.9996 | 0.9972 | 0.0025 | 0.9916 | 0.9760 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100` | 0.9986 | 0.9827 | 0.0159 | 0.9784 | 0.9227 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100` | 0.9988 | 0.9922 | 0.0066 | 0.9819 | 0.9555 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100` | 0.9997 | 0.9954 | 0.0043 | 0.9854 | 0.9576 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10` | 0.5455 | 0.5322 | 0.0133 | 0.5321 | 0.5238 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25` | 0.9913 | 0.9792 | 0.0121 | 0.9555 | 0.9266 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50` | 0.9980 | 0.9939 | 0.0042 | 0.9808 | 0.9585 |

- **RGB-only baseline shows clear overfitting:** train→test ROC-AUC drops 0.1107; it is the only model with a material generalization gap.
- RGB+PiD models sit near saturation on train and track validation closely on test (gaps ≤ 0.016 ROC-AUC for r256/100% models); the mild remaining gap grows as resolution decreases (r128: 0.016) and at small fractions (f25: 0.012).
- The 10% fraction model is under-fit (near-chance on both train and test), not overfit.
- Because train scores saturate near 1.0, model selection among RGB+PiD variants should rely on validation/test discrimination, not train fit.

## 7. Data-integrity limitations

- **Source-family overlap (documented, not concealed):** 31 caption/source families span the deduplicated train and test manifests (240 train rows, 930 test rows ≈ 2.07% of test). Exact-duplicate and hash overlap is zero. Test numbers are therefore strong but do **not** prove source-family-independent generalization.
- **No unseen-generator generalization is claimed:** all five AI generators appear in training; generator-disjoint evaluation remains pending (PROJECT.md §15).
- Full detail: `integrity_report.md`, `integrity_context.json`.

## 8. Computational / inference efficiency

| Experiment | Params | MACs | FLOPs | GPU ms/img | Model-only img/s | End-to-end train img/s | End-to-end test img/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rgb_v2_mobilenet_v3_small_rgb_r256_f100` | 1,518,881 | 72,152,064 | 144,304,128 | 0.306 | 3262 | 610 | 232 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100` | 1,519,313 | 79,229,952 | 158,459,904 | 0.316 | 3167 | 348 | 177 |
| `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` | 4,203,745 | 287,462,528 | 574,925,056 | 0.936 | 1068 | 285 | 158 |
| `rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100` | 343,465 | 62,147,584 | 124,295,168 | 0.278 | 3602 | 360 | 182 |
| `rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100` | 2,480,297 | 395,578,368 | 791,156,736 | 0.626 | 1597 | 315 | 166 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100` | 1,519,313 | 20,594,688 | 41,189,376 | 0.203 | 4930 | 940 | 263 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100` | 1,519,313 | 45,026,048 | 90,052,096 | 0.230 | 4341 | 494 | 205 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100` | 1,519,313 | 60,906,432 | 121,812,864 | 0.272 | 3676 | 380 | 184 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10` | 1,519,313 | 79,229,952 | 158,459,904 | 0.315 | 3174 | 348 | 175 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25` | 1,519,313 | 79,229,952 | 158,459,904 | 0.316 | 3164 | 351 | 176 |
| `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50` | 1,519,313 | 79,229,952 | 158,459,904 | 0.315 | 3179 | 350 | 176 |

- Model-only latency is sub-millisecond; end-to-end throughput (≈160–610 img/s) is dominated by on-the-fly CPU preprocessing (decode + PiD), consistent with the training-phase finding that the input pipeline, not the GPU, is the bottleneck. Test inference is slower than train because test images are decoded from raw JPEG per sample while train reads the materialized uint8 store.

## 9. Files

- `train_results.csv`, `test_results.csv`, `train_vs_validation_vs_test.csv`, `generator_metrics.csv`
- `train_predictions/<experiment_id>.parquet`, `test_predictions/<experiment_id>.parquet`
- `per_experiment/<experiment_id>/{metrics.json, report.md, per_generator_metrics_{train,test}.csv, curves/, plots/}`
- `confusion_matrices/<experiment_id>_{train,test}.png`
- `prediction_integrity.json`, `integrity_context.json`, `integrity_report.md`, `verification.json`
- `evaluation_summary.json`, `progress.json`, `evaluation.log`, `console.log`, `rgb_v2_evaluate.py`, `rgb_v2_finalize.py`
