# Block 2 — Three-Pathway Image Analysis Architecture

## Purpose

Block 2 transforms or exposes the canonical Block 1 images (`256 x 256` RGB `uint8`) through **three independent pathways**, each with its own data interface and output contract for Block 3:

1. **Forensic Pipeline (`src/forensics/`)** — extracts and selects handcrafted low-level forensic features.
2. **RGB Pipeline (`src/rgb/`)** — computes spatial Lab local-correlation and PiD residual maps on the fly.
3. **Autoencoder (AE) Data Interface (`src/ae/dataset.py`, `src/ae/loader.py`)** — provides class-filtered and shared evaluation access to canonical Block 1 images.

```text
                        Block 1 (Canonical RGB)
        train: data/processed/train/ | val/test: raw Parquet (on-demand)
                                  │
           ┌──────────────────────┼──────────────────────┐
           ↓                      ↓                      ↓
    Forensic Pipeline        RGB Pipeline        AE Data Interface
    (Branches A-E + F)      (Branches A-C)      (Real / AI / Eval)
           │                      │                      │
           ↓                      ↓                      ↓
 data/forensic_dataset/     On-the-fly tensors    Direct Block 1 tensors
  (42k x 111 persisted)     (Modes A/B/C/D:       (class_filter='real'/'ai'/None,
  + on-demand cache          3/6/6/9 channels;     zero image duplication)
                             no duplicate dataset)
```

---

## Pathway 1 — Forensic Pipeline (`src/forensics/`)

The canonical forensic pipeline contains five branches producing **111 scalar float32 features**:

| Branch | Subbranch | Domain / Description | Canonical Count |
|---|---|---|---:|
| A | `A1_FFT` (4) + `A2_SYNTH` (30) | Frequency / periodicity | 34 |
| B | `B_HAAR` | Haar wavelet 3-level subband statistics | 30 |
| C_LBP | `C_LBP` | Rotation-invariant uniform LBP texture | 16 |
| D_MFR | `D_MFR` | 3×3 median filter residual statistics | 5 |
| E | `E1_DCT` (10) + `E2_RESP` (8) + `E3_PHASE` (4) + `E4_GRID` (4) | JPEG / compression-aware forensics | 26 |
| | | **Total Canonical Bank** | **111** |

- **Feature Analysis & Selection (Branch F, `src/forensics/branch_f/`):** Train-only validity, univariate effective ROC-AUC and MI, 111×111 Pearson/Spearman redundancy matrices, complementarity, generator stability, compression degradation, and mRMR selection for budgets `111, 64, 32, 16, 8`.
- **Output Contract:** Materialized training dataset at `data/forensic_dataset/` (`features.parquet`, `selected/features_{8,16,32,64,111}.parquet`, `feature_registry.{csv,json}`, `dataset_manifest.csv`, `dataset_metadata.json`), consumed via `ForensicDataset` (`src/forensics/dataset.py`). Validation and test forensic features are extracted and cached on demand under `outputs/feature_cache/` (`src/training/forensic_features.py`).
- **Ablation Alternatives (Isolated):** `C_GLCM` (24), `C_LBP_EDGE` (16), `D_HIGHPASS` (5), `D_LAPLACIAN` (5).

---

## Pathway 2 — RGB Pipeline (`src/rgb/`)

The RGB pipeline retains spatial image structure and operates **on the fly** from Block 1 images (`RGBDataset` in `src/rgb/dataset.py`, `RGBSplitDataset` in `src/rgb/split_dataset.py`):

- **Branch A (`src/rgb/branch_a_lab/`):** CIE Lab conversion (`cv2.COLOR_RGB2LAB`, float32) followed by `7x7` sliding-window Pearson correlation maps for `(L, a)`, `(L, b)`, and `(a, b)` -> `[3, R, R]` in `[-1, 1]`.
- **Branch B (`src/rgb/branch_b_nqp/pid.py`):** Active **PiD** (Projected Inversion Dynamics) ITU-R BT.601 full-range YCbCr round-trip residual with `s=0.2` and clipped reconstruction -> `[3, R, R]` signed residuals in `[-255, 255]` (DEC-015). NQP (`probe.py`, `pilot.py`) is retained for research reproducibility only.
- **Branch C (`src/rgb/branch_c_validation/`):** Quality-control validation of shapes, ranges, finite values, and 1:1 Block 1 ID alignment.
- **Output Contract (Input Modes):**
  - Mode `A`: Original RGB (`[3, R, R]`)
  - Mode `B`: Original RGB + Lab maps (`[6, R, R]`)
  - Mode `C`: Original RGB + PiD residual maps (`[6, R, R]`)
  - Mode `D`: Original RGB + Lab maps + PiD residual maps (`[9, R, R]`)
  - Supported resolutions `R`: `128, 192, 224, 256`. **No separate persistent RGB image dataset is required or created.**

---

## Pathway 3 — Autoencoder (AE) Data Interface (`src/ae/dataset.py`, `src/ae/loader.py`)

The AE Block 2 interface exposes canonical Block 1 images directly to dual reconstruction models without creating a duplicate image dataset:

- **Class-Specific Training Loaders:**
  - `RealAEDataset` (`class_filter="real"`, `label_a == 0`, 7,000 training images).
  - `AIAEDataset` (`class_filter="ai"`, `label_a == 1`, 35,000 training images).
- **Shared Evaluation Loader:**
  - `AEDataset` / `AEDictAdapter` (`class_filter=None`) yields identical unfiltered validation/test samples (`[3, 256, 256]` float32 in `[0, 1]`, `label_a`, `sample_idx`, `image_id`, `split`) for both Real AE and AI AE.
- **Compact Feature Cache (Branch B2, `src/ae/feature_dataset.py`):**
  - For the feature-based AE pathway, `extract_features_from_dataset` caches only `[N, D]` pooled MobileNetV3 vectors and metadata under `outputs/ae_feature_cache/` (never raw RGB duplicates).

See [`docs/AE_PIPELINE.md`](AE_PIPELINE.md) for the full AE specification.

---

## Block 2 Completion Status

- [x] **Forensic Pipeline:** Branches A–E (111 features), Branch F (mRMR), `data/forensic_dataset/` (42,000 rows), `ForensicDataset` — **89/89 tests PASS**.
- [x] **RGB Pipeline:** Branch A (Lab), Branch B (PiD YCbCr `s=0.2`), Branch C (validation), on-the-fly `RGBDataset` / `RGBSplitDataset` (Modes A–D) — **30/30 tests PASS**.
- [x] **AE Data Interface:** `AEDataset`, `RealAEDataset`, `AIAEDataset`, `AEDictAdapter`, `InMemoryFeatureDataset` — implemented and unit-tested in `src/ae/tests/`.
