# CHANGELOG.md

# Project Change Log

This file records important project changes, discoveries, failures, fixes, and methodological updates.

It is historical documentation.

Do not rewrite history merely to make the project appear cleaner.

---

## 2026-09-19 — Project Documentation Initialized

### Added

- `AGENTS.md`
- `PROJECT.md`
- `DECISIONS.md`
- `CHANGELOG.md`

### Purpose

Established the initial operating rules, current project state, finalized decisions, and historical change log.

---

## Dataset Preparation

### Completed

- Defactify selected as the primary dataset.
- Dataset downloaded.
- Raw dataset stored under `data/defactify/`.
- Initial dataset integrity audit completed.

### Discovered

- Dataset contains substantial variation in native image resolution.
- Caption information is extensively reused across the dataset.
- Real and AI-generated classes are imbalanced.
- Generator/source metadata exists and must remain outside detector input.

### Methodological consequence

The dataset requires additional confound/leakage analysis before the main forensic experiments.

---

## Important Rule

Future entries should contain enough information to answer:

1. What changed?
2. Why did it change?
3. What was discovered?
4. What broke?
5. How was it fixed?
6. What was verified?
7. Did the change affect the methodology?

Do not record unverified claims as results.

---

## 2026-09-19 — Block 1 Phase 1: Defactify Confound & Leakage Audit (COMPLETE)

### Added

- `src/analysis/defactify_confound_audit.py` — 877-line full-dataset streaming audit.
- `src/analysis/defactify_confound_audit_report.json` — machine-readable full results.
- `src/analysis/defactify_confound_audit_summary.md` — human-readable summary.

### Key Findings (RESULT — verified from 96,000 images)

1. **Aspect ratio confound:** 100% of AI images are square; 97.46% of real images are non-square. A naive resize would create a geometric class-correlated confound.
2. **Deterministic AI resolutions:** SD2.1=768×768, SDXL=1024×1024, SD3=1024×1024, DALL-E3=270×270, Midjourney=436×436.
3. **Real image diversity:** 842 distinct resolutions; 73.5% landscape, 23.96% portrait, 2.54% square.
4. **Quantization tables:** Identical across all 96,000 images (IJG Q75, 4:2:0 chroma). Format/compression is not a usable detector signal.
5. **Exact duplicates:** 19 groups (71 images), all Midjourney v6. 7 train↔val, 8 train↔test, 3 val↔test cross-split duplicates. Zero real↔AI duplicates.
6. **Caption reuse:** All 5 AI generators share all 9,879 real-image captions. Captions cannot be used as real/AI discriminators.
7. **Accounting:** Perfect 16,000/16,000 per generator, zero nulls, stratified by generator.

### Methodological consequence

The aspect-ratio confound finding justified and confirmed the canonical preprocessing choice (largest centered square crop) as the scientifically defensible approach.

---

## 2026-09-19 — Block 1 Phase 2: Canonical Preprocessing Pipeline (COMPLETE)

### Added

- `src/data/__init__.py` — package init exposing preprocessing + loader.
- `src/data/preprocessing.py` — canonical crop+resize module.
- `src/data/loader.py` — `DefactifyDataset` PyTorch Dataset backed by Parquet.
- `src/data/tests/__init__.py` — test package init.
- `src/data/tests/test_preprocessing.py` — 7 verification tests.
- `src/data/tests/run_tests.py` — standalone test runner (no pytest required).

### Decision Formalized

DEC-008 added to DECISIONS.md: canonical preprocessing is centered square crop → bilinear resize 256×256. "exact spatial preprocessing method" removed from pending list.

### Verification (RESULT — all tests executed)

```
Block 1 — Preprocessing Test Suite
======================================================================
  PASS  Test 1 — Landscape 640×480 → crop 480×480 → resize 256×256
  PASS  Test 2 — Portrait 480×640 → crop 480×480 → resize 256×256
  PASS  Test 3 — Square 1024×1024 → identity crop → 256×256
  PASS  Test 4 — Square 270×270 → identity crop → 256×256
  PASS  Test 5 — RGB output, 256×256, deterministic
  PASS  Test 6 — Metadata isolation (path/caption/label_b blocked)
  PASS  Test 7 — Raw data integrity (git diff data/defactify/ == empty)
======================================================================
Result: 7 passed, 0 failed out of 7 tests.
```

Exit code: 0. No raw data modified.

---

## 2026-09-19 — Block 1 Correction: Loader Redesign + Extended Verification

### Problem (PROBLEM)

The initial `loader.py` used `pq.read_table(fpath)` followed by
`table.to_batches()`. This loaded each entire Parquet file into RAM first
and stored all JPEG byte arrays (for all rows in the split) in `self._rows`.
For the 7 GB Defactify dataset this is not acceptable.

### Fix (FIX)

Rewrote `loader.py` with a **lightweight index design**:

- `__init__` opens `pq.ParquetFile` handles (footer metadata only, kilobytes).
- `__init__` reads label columns (`Label_A`, optionally `Label_B`/`Caption`)
  row-group by row-group to build a flat `_IndexEntry` list.
- Each `_IndexEntry` stores only `(file_idx, rg_idx, row_in_rg, label_a)` — no bytes.
- `__getitem__` fetches the Image column for the required row group on demand,
  extracts one row's bytes, preprocesses, discards the byte object.

**Memory model verified (RESULT):**

```
_IndexEntry size:       80 bytes/entry
Total index (42k train): ~3.3 MB
JPEG bytes in RAM at init: 0
Decoded images in RAM: 0
Tensor cache: None
```

### Additional Problem (PROBLEM)

Test 7 used `git diff HEAD -- data/defactify/` as the immutability check.
`git check-ignore` confirmed that `data/defactify/` is excluded by
`.gitignore:7:/data/`, so an empty git diff proves nothing about these
untracked files.

### Fix (FIX)

Replaced Test 7 with a file-size + SHA-256 of first 64 KB check across all
17 Parquet files. Captures pre-test state and re-verifies within the same
process run. Does not hash all 7 GB.

### Documentation Fix

Corrected wording in `preprocessing.py` that claimed BILINEAR introduces
"no aliasing artifacts from random ops" — too strong for a forensic project.
Replaced with: "BILINEAR interpolation is deterministic and is applied
identically to every sample. The interpolation operation modifies image
frequency content and is therefore part of the standardized preprocessing
contract." Interpolation method unchanged.

### Added

- `src/data/tests/test_loader.py` — 7 loader tests (A–G) against real Parquet data.
- `run_tests.py` updated to run both preprocessing (1–7) and loader (A–G) suites.

### Verification (RESULT — all 14 tests executed)

```
Block 1 — Preprocessing Tests (1–7)
======================================================================
  PASS  Test 1 — Landscape 640×480 → crop 480×480 → resize 256×256
  PASS  Test 2 — Portrait 480×640 → crop 480×480 → resize 256×256
  PASS  Test 3 — Square 1024×1024 → identity crop → 256×256
  PASS  Test 4 — Square 270×270 → identity crop → 256×256
  PASS  Test 5 — RGB output, 256×256, deterministic
  PASS  Test 6 — Metadata isolation (path/caption/label_b blocked)
  PASS  Test 7 — Raw data immutability (file-size + 64KB SHA-256)

Block 1 — Loader Tests (A–G)
======================================================================
  PASS  Test A — Train split length == 42,000
  PASS  Test B — Validation split length == 9,000
  PASS  Test C — Test split length == 45,000
  PASS  Test D — Real Parquet sample: shape [3,256,256] float32 [0,1]
  PASS  Test E — Both classes (Label_A=0 and =1) loadable
  PASS  Test F — Detector mode returns exactly (image, label_a)
  PASS  Test G — Audit mode returns (image, label_a, label_b, caption)

Exit code: 0. No raw data modified (verified by file-size + SHA-256 check).

---

## 2026-09-19 — Block 1 Materialized Training Pipeline & Module Registry (COMPLETE)

### Architectural Refinement (DEC-009)

Separated the Block 1 responsibilities into an asymmetric architecture:
1. **Training:** Raw $\to$ Canonical Preprocessing $\to$ Materialized versioned Parquet dataset (`data/processed/train_v1/`) + `manifest.json`.
2. **Validation / Test:** Processed on demand via `DefactifyDataset` from raw Parquet files without permanent materialization.

### Added

- `src/data/materializer.py` — Training materialization pipeline with deterministic batch flushing (1,000 samples $\approx 196.6$ MB buffer), versioning, and JSON manifest generation.
- `src/data/processed_loader.py` — High-speed PyTorch dataset reader for materialized training Parquet data.
- `src/data/tests/test_materializer.py` — 9 unit tests covering materialization count, tensor shape/dtype/range, label alignment, absence of forbidden metadata, determinism, train/eval parity, corrupt input handling, idempotency, and manifest counts.
- `docs/MODULE_MAP.md` — Complete module inventory mapping responsibilities, inputs, outputs, interfaces, dependencies, and test coverage.

### Decision Formalized

DEC-009 added to `DECISIONS.md`: Materialized training dataset format (`image_rgb: binary` + `label_a: int32`) and on-demand evaluation path.

### Verification (RESULT — 23/23 tests PASS)

```
Suite 1 — Preprocessing Tests (1–7)
  PASS  Test 1 — Landscape 640×480 → crop 480×480 → resize 256×256
  PASS  Test 2 — Portrait 480×640 → crop 480×480 → resize 256×256
  PASS  Test 3 — Square 1024×1024 → identity crop → 256×256
  PASS  Test 4 — Square 270×270 → identity crop → 256×256
  PASS  Test 5 — RGB output, 256×256, deterministic
  PASS  Test 6 — Metadata isolation (path/caption/label_b blocked)
  PASS  Test 7 — Raw data immutability (file-size + 64KB SHA-256)

Suite 2 — Loader Tests (A–G)
  PASS  Test A — Train split length == 42,000
  PASS  Test B — Validation split length == 9,000
  PASS  Test C — Test split length == 45,000
  PASS  Test D — Real Parquet sample: shape [3,256,256] float32 [0,1]
  PASS  Test E — Both classes (Label_A=0 and =1) loadable
  PASS  Test F — Detector mode returns exactly (image, label_a)
  PASS  Test G — Audit mode returns (image, label_a, label_b, caption)

Suite 3 — Materializer Tests (C–K)
  PASS  Test C — Materialization: sample count matches SMOKE_N
  PASS  Test D — Materialization: shape [3,256,256] float32 [0,1]
  PASS  Test E — Materialization: labels match raw Parquet
  PASS  Test F — Materialization: no forbidden metadata columns
  PASS  Test G — Materialization: deterministic (byte-identical runs)
  PASS  Test H — Both paths: same canonical image for same source
  PASS  Test I — Corrupt image bytes: raised exception (caught)
  PASS  Test J — Overwrite idempotent (same output on repeat)
  PASS  Test K — Manifest counts match actual Parquet rows

TOTAL: 23 passed, 0 failed out of 23 tests.
```

- Real 50-sample materialization smoke test executed and verified (output verified, pixel delta with direct preprocessing = 0.0, cleaned up).
- Raw data immutability confirmed.
- Exit code: 0.

---

## 2026-09-19 — Block 2 Phase 1: Branch A Forensic Features (Frequency / Periodicity) (COMPLETE)

### Added

- `src/forensics/__init__.py` — Package root exposing `extract_branch_a_features`, `standard_fft_features`, `synthbuster_periodicity_features`, and core math helpers.
- `src/forensics/frequency.py` — Standard Fourier analysis module extracting normalized radial frequency energy bands (`fft_low_freq_ratio`, `fft_mid_freq_ratio`, `fft_high_freq_ratio`) and `fft_spectral_centroid` from DC-subtracted grayscale images, plus separated diagnostic maps generator.
- `src/forensics/synthbuster.py` — Synthbuster-inspired periodicity module extracting cross-difference residuals ($256 \times 256 \to 255 \times 255$), per-channel ($R, G, B$) 2D FFTs, directional frequency peak means ($x, y, d$) at periods $(2, 4, 8)$, and residual high-frequency ratios.
- `src/forensics/tests/__init__.py` — Test package init.
- `src/forensics/tests/test_frequency.py` — 10 comprehensive unit tests covering contracts, shapes, determinism, RGB independence, safety on zero/constant inputs, pattern discrimination, and real-image smoke extraction.
- `src/forensics/tests/run_tests.py` — Standalone test runner for Branch A.

### Reused / Refactored Historical Notebook Code

- Extracted and preserved mathematical logic from `analysis_800_v1(5).ipynb`:
  1. `frequency_radius()` — Vectorized 2D normalized frequency radius grid $[H, W]$.
  2. `standard_fft_features()` (refactored from `fft_features()`) — DC removal via mean subtraction, orthonormal 2D FFT (`norm="ortho"`), quadrant centering (`fftshift`), and radial energy band partitions.
  3. `cross_difference()` — Vectorized 2D residual operator producing $[B, C, H-1, W-1]$.
  4. `synthbuster_periodicity_features()` (refactored from `synthbuster_peak_features()`) — Per-channel 2D FFT, directional peak sampling at periods $(2, 4, 8)$ in $x, y, d$ offsets, and residual high-frequency ratio.
- Discarded exploratory $800+800$ dataset loading, plots, statistics, and AUC claims.
- Isolated diagnostic maps (`fft_logmag_map`, `fft_phase_map`, `fft_radial_power`) into a dedicated helper to ensure exactly 34 scalar features enter the detector contract.

### Contract Formalized (RESULT — Exactly 34 Scalar Features)

- **A1 Standard FFT (4 scalars):** `fft_low_freq_ratio`, `fft_mid_freq_ratio`, `fft_high_freq_ratio`, `fft_spectral_centroid`.
- **A2 Synthbuster-Inspired Periodicity (30 scalars):** `synth_{r,g,b}_p{2,4,8}_{x,y,d}_mean` (27 scalars) and `synth_{r,g,b}_fft_highfreq_ratio` (3 scalars).

### Verification (RESULT — All Tests Executed and Passing)

```
Block 2 — Branch A (Frequency / Periodicity) Test Suite
======================================================================
  PASS  test_01_a1_standard_fft_contract
  PASS  test_02_a2_synthbuster_contract
  PASS  test_03_unified_branch_a_contract
  PASS  test_04_cross_difference_geometry_and_arithmetic
  PASS  test_05_determinism
  PASS  test_06_rgb_channel_independence_in_a2
  PASS  test_07_numerical_safety_zero_and_constant_inputs
  PASS  test_08_distinct_images_produce_distinct_features
  PASS  test_09_diagnostics_isolation
  PASS  test_10_smoke_real_canonical_tensor
======================================================================
Result: 10 passed, 0 failed, 0 errors out of 10 tests (0.99s).
```

- Block 1 test suite re-verified: 23/23 tests PASS (`src/data/tests/run_tests.py`).
- Single-sample smoke test on Defactify train image verified: 34 features extracted, 100% finite, deterministic.
- Exit code: 0. No raw data modified.

---

## 2026-09-19 — Block 2 Phase 1: Structural Refactor into Final Forensic Architecture (COMPLETE)

### Purpose

Reorganized the working Block 2 — Branch A implementation into the final modular forensic architecture (`src/forensics/branch_a_frequency/`, `src/forensics/pipeline.py`, `src/forensics/run_forensic_pipeline.py`) to prepare for future branch additions (B, C, D, E) without cross-branch dependencies.

### Changes Made

- **Branch A Modularization:**
  - Created `src/forensics/branch_a_frequency/fft.py` (A1 Standard Fourier analysis + separated diagnostics).
  - Created `src/forensics/branch_a_frequency/synthbuster.py` (A2 Synthbuster-inspired periodicity analysis).
  - Created `src/forensics/branch_a_frequency/features.py` (Branch A composition layer).
  - Created `src/forensics/branch_a_frequency/__init__.py` (Branch A package API).
  - Removed flat files `src/forensics/frequency.py` and `src/forensics/synthbuster.py`.
- **Pipeline Orchestration:**
  - Created `src/forensics/pipeline.py` exposing `ForensicPipeline(branches=["A"])` with dynamic branch dispatch and deterministic feature combining.
  - Created `src/forensics/run_forensic_pipeline.py` providing CLI runner capabilities for dataset splits and synthetic smoke testing.
  - Updated `src/forensics/__init__.py` to export `ForensicPipeline` and unified feature extractors.
- **Tests Reorganization:**
  - Replaced `test_frequency.py` with `src/forensics/tests/test_branch_a_frequency.py` (11 tests covering all Branch A properties + `ForensicPipeline` branch validation and execution equivalence).
  - Updated `src/forensics/tests/run_tests.py`.

### Invariance & Numerical Equivalence Verified (RESULT)

- **Zero Mathematical Changes:** Grayscale weights, DC mean subtraction, orthonormal FFT, cross-difference geometry, peak coordinate indexing, and band definitions remain 100% identical.
- **Bit-Exact Numerical Parity:** Tested before vs after refactoring on deterministic seed tensor — Maximum delta across all 34 features = `0.0000000000e+00`.
- **Test Suite:** 11/11 PASS in `src/forensics/tests/run_tests.py` (0.94s).
- **Block 1 Regression Suite:** 23/23 PASS in `src/data/tests/run_tests.py` (exit code 0).
- **CLI Runner Smoke Test:** 3 samples from Defactify train split extracted at ~2.99 ms/image with 100% finite features.
- **Raw Data Immutability:** `data/defactify/` remains untouched.

---

## 2026-09-19 — Block 2 Phase 2: Branch B Forensic Features (Wavelet / 3-Level Haar DWT) (COMPLETE)

### Purpose

Implemented and verified Block 2 — Branch B: Wavelet feature extraction using a pure PyTorch 3-level 2D Haar Discrete Wavelet Transform (DWT) on canonical grayscale images.

### Added

- `src/forensics/branch_b_wavelet/haar.py` — Pure PyTorch 2D separable Haar wavelet decomposition module implementing `haar_2d_level` and `haar_dwt_3level` ($256 \to 128 \to 64 \to 32$).
- `src/forensics/branch_b_wavelet/features.py` — 30-feature scalar extraction module implementing `safe_entropy`, subband energy, absmean, entropy, and global `detail_energy_ratio`.
- `src/forensics/branch_b_wavelet/__init__.py` — Clean Branch B package API.
- `src/forensics/tests/test_branch_b_wavelet.py` — 11 comprehensive unit tests covering contracts, multiscale dimensions, Parseval energy conservation, ratio arithmetic, entropy properties, reference equivalence, determinism, numerical safety, pattern orientation sensitivity, real-image smoke extraction, and multi-branch pipeline integration.

### Modified

- `src/forensics/pipeline.py` — Registered Branch B (`"B"`) in `ForensicPipeline`, enabling `branches=["A"]` (34 features), `branches=["B"]` (30 features), and `branches=["A", "B"]` (64 features).
- `src/forensics/__init__.py` — Exported Branch B interfaces and helpers.
- `src/forensics/tests/run_tests.py` — Master test runner updated to execute all 22 tests across Branch A and Branch B.
- `src/forensics/tests/test_branch_a_frequency.py` — Updated unimplemented branch exception check from `"B"` to `"C"`.
- `docs/MODULE_MAP.md` — Updated module inventory and architectural specifications for Branch B.

### Haar Coefficient Convention & Mathematical Specifications

- **Separable 2D Orthonormal Haar Basis:**
  - Spatial 2x2 grid: $x_{00} = x[\dots, 0::2, 0::2]$, $x_{01} = x[\dots, 0::2, 1::2]$, $x_{10} = x[\dots, 1::2, 0::2]$, $x_{11} = x[\dots, 1::2, 1::2]$.
  - Approximation: $LL = (x_{00} + x_{01} + x_{10} + x_{11}) \times 0.5$
  - Horizontal detail: $LH = (x_{00} - x_{01} + x_{10} - x_{11}) \times 0.5$
  - Vertical detail: $HL = (x_{00} + x_{01} - x_{10} - x_{11}) \times 0.5$
  - Diagonal detail: $HH = (x_{00} - x_{01} - x_{10} + x_{11}) \times 0.5$
- **Sign Invariance:** Summary statistics ($\text{mean}(S^2)$, $\text{mean}(|S|)$, Shannon histogram entropy) are strictly sign-invariant, ensuring feature robustness.
- **Pure PyTorch Runtime:** Zero runtime dependency on external wavelet libraries (`pywt` used only as an optional verification reference in unit tests).
- **Detail Energy Ratio Definition:**
  - Numerator: $\text{total\_detail\_energy} = \sum_{l=1}^3 \left( \text{energy}(LH_l) + \text{energy}(HL_l) + \text{energy}(HH_l) \right)$
  - Denominator: $\text{total\_energy} = \text{energy}(LL_3) + \text{total\_detail\_energy}$
  - Ratio: $\text{detail\_energy\_ratio} = \frac{\text{total\_detail\_energy}}{\text{total\_energy} + 10^{-12}}$
- **Feature Set (Exactly 30 Scalars):**
  - $LL_3$: `LL3_energy`, `LL3_entropy` (2 scalars)
  - Detail subbands $LH_3, HL_3, HH_3, LH_2, HL_2, HH_2, LH_1, HL_1, HH_1$: `{band}_energy`, `{band}_absmean`, `{band}_entropy` (27 scalars)
  - Global ratio: `detail_energy_ratio` (1 scalar)

### Verification (RESULT — All Suites Executed and Passing)

```
Block 2 — Forensic Feature Extraction & Pipeline Test Suite
======================================================================
  PASS  test_01_a1_standard_fft_contract
  PASS  test_02_a2_synthbuster_contract
  PASS  test_03_unified_branch_a_contract
  PASS  test_04_cross_difference_geometry_and_arithmetic
  PASS  test_05_determinism
  PASS  test_06_rgb_channel_independence_in_a2
  PASS  test_07_numerical_safety_zero_and_constant_inputs
  PASS  test_08_distinct_images_produce_distinct_features
  PASS  test_09_diagnostics_isolation
  PASS  test_10_smoke_real_canonical_tensor
  PASS  test_11_forensic_pipeline_orchestration
  PASS  test_01_branch_b_contract
  PASS  test_02_haar_subband_shapes
  PASS  test_03_haar_parseval_energy_conservation
  PASS  test_04_detail_energy_ratio_math
  PASS  test_05_safe_entropy_properties
  PASS  test_06_reference_equivalence_and_pywt_comparison
  PASS  test_07_determinism
  PASS  test_08_numerical_safety
  PASS  test_09_pattern_discrimination
  PASS  test_10_smoke_real_canonical_tensor
  PASS  test_11_forensic_pipeline_multibranch
======================================================================
Result: 22 passed, 0 failed, 0 errors out of 22 tests (1.14s).
```

- **Branch A Invariance:** Bit-exact $\Delta = 0.0000000000e+00$ verified across all 34 Branch A features.
- **Block 1 Regression Suite:** 23/23 tests PASS (`src/data/tests/run_tests.py`).
- **Raw Data Immutability:** `data/defactify/` remains untouched (17 files, 7,509,031,418 bytes).
- **Exit Code:** 0.

---

## 2026-09-19 — Block 2 Phase 3: Branch C Forensic Features (Local Texture: LBP, GLCM, Edge-Guided LBP) (COMPLETE)

### Purpose

Implemented and verified Block 2 — Branch C: Local Texture feature extraction, introducing three independently selectable, alternative texture pipelines:
1. `C_LBP`: Standard rotation-invariant uniform Local Binary Pattern ($P=8, R=1$, 16 scalar features).
2. `C_GLCM`: Multi-distance Gray-Level Co-occurrence Matrix ($N_g=16, d \in \{1, 2, 4\}$, 24 scalar features).
3. `C_LBP_EDGE`: Canny edge-guided LBP candidate (16 scalar features).

In accordance with project decisions, alternative texture descriptors are isolated and never automatically combined into a single feature vector.

### Added

- `src/forensics/branch_c_texture/lbp.py` — Vectorized rotation-invariant uniform LBP computation, deterministic Canny edge detection, and masked LBP histogram and summary statistics extraction.
- `src/forensics/branch_c_texture/glcm.py` — Gray-Level Co-occurrence Matrix module with 16-level linear quantization, symmetrical multi-distance computation ($d \in \{1, 2, 4\}$ across 4 standard angles), and Haralick texture property extraction.
- `src/forensics/branch_c_texture/features.py` — Branch C composition layer exposing `extract_branch_c_lbp_features` (16 scalars), `extract_branch_c_glcm_features` (24 scalars), `extract_branch_c_lbp_edge_features` (16 scalars), and `rgb_to_gray`.
- `src/forensics/branch_c_texture/__init__.py` — Clean Branch C package API.
- `src/forensics/tests/test_branch_c_texture.py` — 12 comprehensive unit tests covering contracts, mathematical properties, edge cases, determinism, numerical safety on pathological inputs, texture discrimination, real-sample smoke extraction, pipeline isolation, and multi-branch composition.

### Modified

- `src/forensics/pipeline.py` — Registered `C_LBP`, `C_GLCM`, and `C_LBP_EDGE` in `ForensicPipeline`. Added validation requiring explicit selection if generic `"C"` is passed.
- `src/forensics/__init__.py` — Exported Branch C extractors and helpers.
- `src/forensics/run_forensic_pipeline.py` — Updated CLI runner with Branch C alternatives and defaults.
- `src/forensics/tests/run_tests.py` — Updated master test runner to execute all 34 forensic tests.
- `src/forensics/tests/test_branch_a_frequency.py` — Updated branch exception test to verify `ValueError` on `"C"` and `NotImplementedError` on `"D"`.
- `docs/MODULE_MAP.md` — Updated module inventory and architectural specifications for Branch C.

### Mathematical Specifications & Feature Sets

1. **Grayscale Standard:** ITU-R BT.601 luminance $Y = 0.299 R + 0.587 G + 0.114 B$ on canonical $256 \times 256$ images.
2. **Standard Uniform LBP (`C_LBP` — Exactly 16 Scalars):**
   - $P = 8, R = 1$, replicate 1-pixel padding.
   - Circular bit transitions $U \le 2$ mapped to bin index = number of 1s in pattern ($0 \dots 8$); $U > 2$ mapped to bin 9.
   - Bins: 10 normalized histogram probabilities (`lbp_bin_0` to `lbp_bin_8`, `lbp_bin_nonuniform`).
   - Summary stats: `lbp_entropy`, `lbp_uniformity`, `lbp_dominant_bin`, `lbp_mean_code`, `lbp_std_code`, `lbp_nonuniform_ratio`.
3. **Gray-Level Co-occurrence Matrix (`C_GLCM` — Exactly 24 Scalars):**
   - $N_g = 16$ gray levels, distances $d \in \{1, 2, 4\}$, angles $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$, symmetric and normalized.
   - 6 Haralick statistics: *Contrast, Dissimilarity, Homogeneity, Energy, Correlation, Entropy*.
   - 18 directional means across the 3 distances + 6 directional standard deviations at scale $d=1$ (measuring textural anisotropy).
4. **Edge-Guided LBP Candidate (`C_LBP_EDGE` — Exactly 16 Scalars):**
   - Grayscale $\to$ Canny edge detection ($\sigma=1.0, T_{\text{low}}=50, T_{\text{high}}=100$) $\to$ binary edge mask $M \in \{0, 1\}$.
   - LBP histogram and summary statistics extracted strictly on edge-located pixels ($M=1$) with uniform fallback for sparse masks ($|E| < 10$).
   - 10 edge histogram bins + 5 edge summary statistics + 1 edge pixel density metric (`lbp_edge_pixel_density`).

### Verification (RESULT — All Suites Executed and Passing)

```
Block 2 — Forensic Feature Extraction & Pipeline Test Suite
======================================================================
  PASS  test_01_a1_standard_fft_contract
  PASS  test_02_a2_synthbuster_contract
  PASS  test_03_unified_branch_a_contract
  PASS  test_04_cross_difference_geometry_and_arithmetic
  PASS  test_05_determinism
  PASS  test_06_rgb_channel_independence_in_a2
  PASS  test_07_numerical_safety_zero_and_constant_inputs
  PASS  test_08_distinct_images_produce_distinct_features
  PASS  test_09_diagnostics_isolation
  PASS  test_10_smoke_real_canonical_tensor
  PASS  test_11_forensic_pipeline_orchestration
  PASS  test_01_branch_b_contract
  PASS  test_02_haar_subband_shapes
  PASS  test_03_haar_parseval_energy_conservation
  PASS  test_04_detail_energy_ratio_math
  PASS  test_05_safe_entropy_properties
  PASS  test_06_reference_equivalence_and_pywt_comparison
  PASS  test_07_determinism
  PASS  test_08_numerical_safety
  PASS  test_09_pattern_discrimination
  PASS  test_10_smoke_real_canonical_tensor
  PASS  test_11_forensic_pipeline_multibranch
  PASS  test_01_c_lbp_contract
  PASS  test_02_c_glcm_contract
  PASS  test_03_c_lbp_edge_contract
  PASS  test_04_lbp_mathematical_properties_and_mapping
  PASS  test_05_glcm_mathematical_properties_and_quantization
  PASS  test_06_edge_detection_and_sparse_mask_safety
  PASS  test_07_determinism
  PASS  test_08_numerical_safety_pathological_inputs
  PASS  test_09_texture_discrimination
  PASS  test_10_smoke_real_defactify_sample
  PASS  test_11_forensic_pipeline_isolation_and_alternatives
  PASS  test_12_multi_branch_combination
======================================================================
Result: 34 passed, 0 failed, 0 errors out of 34 tests (1.44s).
```

- **Branch A & B Invariance:** Bit-exact $\Delta = 0.0000000000e+00$ verified across all Branch A (34) and Branch B (30) features.
- **Block 1 Regression Suite:** 23/23 tests PASS (`src/data/tests/run_tests.py`).
- **Raw Data Immutability:** `data/defactify/` remains untouched (17 files, 7,509,031,418 bytes).
- **Exit Code:** 0.

---

## 2026-09-19 — Block 2 Phase 4: Branch D Forensic Features (Residual / Error / Noise) (COMPLETE)

### Purpose

Implemented and verified Block 2 — Branch D: Residual / Error / Noise feature extraction, introducing three independent, alternative spatial residual candidate pipelines:
1. `D_HIGHPASS`: Linear Gaussian high-pass residual ($5 \times 5, \sigma=1.0$, 5 candidate scalar features).
2. `D_LAPLACIAN`: Linear discrete 8-neighbor Laplacian 2nd-order spatial-curvature residual ($3 \times 3$, 5 candidate scalar features).
3. `D_MFR`: Nonlinear $3 \times 3$ median filter residual implemented in pure PyTorch (5 candidate scalar features).

In accordance with the approved revised implementation plan:
- `D_HIGHPASS` and `D_LAPLACIAN` are treated as alternative linear residual representations with acknowledged potential overlap.
- `D_MFR` is a nonlinear rank-order residual candidate.
- None of the candidates are assumed to be complementary or proven useful prior to Block 4 empirical evaluation.
- `D_ELA` is deferred to future Branch E (JPEG/compression-aware evidence).
- Standalone cross-difference is omitted because Branch A already uses the identical cross-difference operator as a pre-filter.
- No mandatory composite feature vector is created.

### Added

- `src/forensics/branch_d_residual/highpass.py` — Gaussian high-pass residual module extracting `hp_absmean`, `hp_std`, `hp_energy`, `hp_kurtosis`, `hp_entropy`.
- `src/forensics/branch_d_residual/laplacian.py` — Discrete Laplacian residual module extracting `lap_absmean`, `lap_std`, `lap_energy`, `lap_kurtosis`, `lap_entropy`.
- `src/forensics/branch_d_residual/median_filter.py` — Median filter residual module extracting `mfr_absmean`, `mfr_std`, `mfr_energy`, `mfr_kurtosis`, `mfr_entropy`.
- `src/forensics/branch_d_residual/features.py` — Composition layer exposing `extract_branch_d_highpass_features`, `extract_branch_d_laplacian_features`, `extract_branch_d_mfr_features`.
- `src/forensics/branch_d_residual/__init__.py` — Clean Branch D package API.
- `src/forensics/tests/test_branch_d_residual.py` — 12 comprehensive unit tests covering contracts, shapes, constant-image zero response, filter weights, Scipy reference equivalence, determinism, numerical safety on pathological inputs, pattern discrimination, real-image smoke extraction, and ForensicPipeline integration.

### Modified

- `src/forensics/pipeline.py` — Registered `D_HIGHPASS`, `D_LAPLACIAN`, `D_MFR` and convenience alias `"D"` in `ForensicPipeline`.
- `src/forensics/__init__.py` — Exported Branch D public interfaces and helpers.
- `src/forensics/run_forensic_pipeline.py` — Updated CLI runner `--branches` argument choices and help.
- `src/forensics/tests/run_tests.py` — Master test runner updated to execute all 49 forensic tests.
- `src/forensics/tests/test_branch_a_frequency.py` — Updated unimplemented branch exception assertion from `"D"` to `"E"`.
- `docs/MODULE_MAP.md` — Updated module inventory and architectural specifications for Branch D.

### Mathematical Specifications & Candidate Sets

1. **Grayscale Standard:** ITU-R BT.601 luminance $Y = 0.299 R + 0.587 G + 0.114 B$ on canonical $256 \times 256$ images.
2. **Gaussian High-Pass (`D_HIGHPASS` — 5 Candidate Scalars):**
   - $R_{\text{HP}} = Y - G_{\sigma=1.0} * Y$ ($5 \times 5$, replicate padding).
   - Statistics: `hp_absmean`, `hp_std`, `hp_energy`, `hp_kurtosis`, `hp_entropy`.
3. **Discrete Laplacian (`D_LAPLACIAN` — 5 Candidate Scalars):**
   - $R_{\text{Lap}} = K_{\text{Lap}} * Y$ ($3 \times 3$, 8-neighbor, replicate padding).
   - Statistics: `lap_absmean`, `lap_std`, `lap_energy`, `lap_kurtosis`, `lap_entropy`.
4. **Median Filter Residual (`D_MFR` — 5 Candidate Scalars):**
   - $R_{\text{MFR}} = Y - \text{MedianFilter}_{3 \times 3}(Y)$ (pure PyTorch `F.unfold`, replicate padding).
   - Numerically bit-exact with `scipy.ndimage.median_filter(mode='nearest')` ($\Delta = 0.0$).
   - Statistics: `mfr_absmean`, `mfr_std`, `mfr_energy`, `mfr_kurtosis`, `mfr_entropy`.

### Verification (RESULT — All Suites Executed and Passing)

```
Block 2 — Forensic Feature Extraction & Pipeline Test Suite
======================================================================
  PASS  test_01_a1_standard_fft_contract
  PASS  test_02_a2_synthbuster_contract
  PASS  test_03_unified_branch_a_contract
  PASS  test_04_cross_difference_geometry_and_arithmetic
  PASS  test_05_determinism
  PASS  test_06_rgb_channel_independence_in_a2
  PASS  test_07_numerical_safety_zero_and_constant_inputs
  PASS  test_08_distinct_images_produce_distinct_features
  PASS  test_09_diagnostics_isolation
  PASS  test_10_smoke_real_canonical_tensor
  PASS  test_11_forensic_pipeline_orchestration
  PASS  test_01_branch_b_contract
  PASS  test_02_haar_subband_shapes
  PASS  test_03_haar_parseval_energy_conservation
  PASS  test_04_detail_energy_ratio_math
  PASS  test_05_safe_entropy_properties
  PASS  test_06_reference_equivalence_and_pywt_comparison
  PASS  test_07_determinism
  PASS  test_08_numerical_safety
  PASS  test_09_pattern_discrimination
  PASS  test_10_smoke_real_canonical_tensor
  PASS  test_11_forensic_pipeline_multibranch
  PASS  test_01_c_lbp_contract
  PASS  test_02_c_glcm_contract
  PASS  test_03_c_lbp_edge_contract
  PASS  test_04_lbp_mathematical_properties_and_mapping
  PASS  test_05_glcm_mathematical_properties_and_quantization
  PASS  test_06_edge_detection_and_sparse_mask_safety
  PASS  test_07_determinism
  PASS  test_08_numerical_safety_pathological_inputs
  PASS  test_09_texture_discrimination
  PASS  test_10_smoke_real_defactify_sample
  PASS  test_11_forensic_pipeline_isolation_and_alternatives
  PASS  test_12_multi_branch_combination
  PASS  test_13_mutual_exclusion_of_branch_c_alternatives
  PASS  test_14_empty_and_very_sparse_edge_masks
  PASS  test_15_c_lbp_edge_determinism_and_components
  PASS  test_01_d_highpass_contract
  PASS  test_02_d_laplacian_contract
  PASS  test_03_d_mfr_contract
  PASS  test_04_residual_maps_shapes_and_types
  PASS  test_05_constant_and_zero_image_behavior
  PASS  test_06_exact_kernel_behavior
  PASS  test_07_mfr_scipy_reference_equivalence
  PASS  test_08_determinism
  PASS  test_09_numerical_safety_pathological_inputs
  PASS  test_10_pattern_discrimination
  PASS  test_11_smoke_real_defactify_sample
  PASS  test_12_forensic_pipeline_integration_and_isolation
======================================================================
Result: 49 passed, 0 failed, 0 errors out of 49 tests (1.63s).
```

- **Branch A, B, C Invariance:** Bit-exact invariance verified across Branch A (34), Branch B (30), and Branch C (16/24/16) features.
- **Block 1 Regression Suite:** 23/23 tests PASS (`src/data/tests/run_tests.py`).
- **Raw Data Immutability:** `data/defactify/` remains untouched (17 files, 7,509,031,418 bytes).
- **Exit Code:** 0.

---

## 2026-09-19 — Block 1 Preprocessing Update: Area-Based Downsampling (cv2.INTER_AREA)

### Purpose

Updated the canonical spatial resize step from bilinear interpolation to area-based downsampling (`cv2.INTER_AREA`) in `src/data/preprocessing.py` (DEC-008).

### Decision

"Canonical preprocessing uses largest centered square crop followed by 256×256 area-based resizing (`cv2.INTER_AREA`)."

### Modified

- `src/data/preprocessing.py` — Replaced `PIL` bilinear resize in `resize_to_canonical` with `cv2.resize(..., interpolation=cv2.INTER_AREA)`.
- `src/data/materializer.py` — Updated manifest metadata preprocessing configuration `interpolation` field to `INTER_AREA`.
- `src/data/tests/test_preprocessing.py` — Added direct `cv2.INTER_AREA` reference verification on synthetic test image.
- `DECISIONS.md` — Updated DEC-008 to record area-based resizing (`cv2.INTER_AREA`).
- `PROJECT.md` — Updated DEC-008 summary.
- `docs/MODULE_MAP.md` — Updated preprocessing interface and interpolation constants.

### Verification (RESULT — All Suites Executed and Passing)

- **Block 1 Test Suite:** 23/23 tests PASS (`src/data/tests/run_tests.py`).
- **Block 2 Forensic Test Suite:** 49/49 tests PASS (`src/forensics/tests/run_tests.py`).
- **Real Defactify Smoke Test:** 5/5 sampled images successfully preprocessed with exact shape `[3, 256, 256]`, dtype float32, range in `[0.0, 1.0]`, deterministic and finite.
- **Raw Data Immutability:** `data/defactify/data/` remains untouched (17 files, 7,509,031,418 bytes).
- **Historical Analysis Directories:** `analysis_800x800/` and `first_analysis_own/` untouched.

---

## 2026-09-19 — Block 1 Phase 5: Rebuild Processed Training Dataset as train_v2


### Context

Following the preprocessing change from PIL bilinear resizing to `cv2.INTER_AREA` (see Phase 4 entry above), the canonical processed training dataset was rebuilt from scratch. The previous dataset `data/processed/train_v1/` was produced with OLD bilinear preprocessing and is no longer the canonical dataset.

### Changes

- `src/data/materializer.py` — Bumped `PREPROCESSING_VERSION` from `"v1"` to `"v2"`. The materializer now writes to `data/processed/train_v2/`.
- `DECISIONS.md` — Added DEC-010 recording `train_v2` as the canonical processed training dataset.

### Materialization (RESULT)

- **Output:** `data/processed/train_v2/`
- **Total samples:** 42,000
- **real (label_a=0):** 7,000 — matches raw train split exactly
- **AI (label_a=1):** 35,000 — matches raw train split exactly
- **Decode errors:** 0
- **Manifest:** `preprocessing_version = "v2"`, `interpolation = "INTER_AREA"`, `crop = "largest_centered_square"`
- **Schema:** `image_rgb` (binary, 256×256×3 uint8) + `label_a` (int32) only — no forbidden columns

### Verification (RESULT — All Steps Pass)

1. **Row count:** 42,000 — PASS
2. **Label distribution:** real=7,000, AI=35,000 — matches raw train split exactly — PASS
3. **Schema:** `{image_rgb, label_a}` only, no forbidden columns — PASS
4. **Manifest:** `version=v2`, `interpolation=INTER_AREA`, `total=42000` — PASS
5. **Image validation:** 1,000 sampled images all 256×256×3 uint8, finite — PASS
6. **Determinism:** 10 re-preprocessed raw samples match train_v2 byte-for-byte — PASS
7. **Bilinear vs INTER_AREA diff:** sample 0 (label_a=0) max_diff=46 — confirms preprocessing actually differs — PASS
8. **Raw data immutability:** 17 files, 7,509,031,418 bytes — unchanged — PASS
9. **Analysis directory immutability:** `analysis_800x800/` (1657 files), `first_analysis_own/` (155 files) — untouched — PASS
10. **Block 1 regression tests:** 23/23 PASS (`src/data/tests/run_tests.py`)
11. **Block 2 forensic regression tests:** 49/49 PASS (`src/forensics/tests/run_tests.py`)

### Notes

- `data/processed/train_v1/` is preserved (not deleted). It must not be used as the canonical training dataset.
- `ProcessedTrainDataset()` with no `processed_dir` argument now resolves to `train_v2/` via `get_processed_train_dir()`.
- The correct label distribution is real=7,000 / AI=35,000 — the previous session summary stated 8,000/34,000; that was incorrect. The raw train split has always been 7,000/35,000.

---

## 2026-09-19 — Block 1 Phase 6: Processed Training Dataset Directory Restructuring & Path Cleanup

### Context

To eliminate version ambiguity in runtime paths after rebuilding the processed training dataset with `cv2.INTER_AREA`, the directory structure under `data/processed/` was reorganized into a canonical path (`train/`) and an archival path (`train_old/`).

### Directory Renames (RESULT)

- `data/processed/train_v1/` $\to$ `data/processed/train_old/` (archival/audit dataset from former bilinear preprocessing).
- `data/processed/train_v2/` $\to$ `data/processed/train/` (canonical Block 1 processed training dataset using `cv2.INTER_AREA`).

### Code & Reference Updates

- `src/data/materializer.py`:
  - `materialize_training_dataset()` defaults output to `data/processed/train/`.
  - `get_processed_train_dir()` defaults resolution to `data/processed/train/`.
  - `PREPROCESSING_VERSION = "v2"` preserved for manifest version semantics.
- `src/data/processed_loader.py`: Docstring updated to reference canonical `data/processed/train/`.
- `DECISIONS.md`: DEC-010 updated to record `data/processed/train/` as canonical and `train_old/` as archival.
- `PROJECT.md`: Section 18 updated with DEC-010 canonical path.
- `docs/MODULE_MAP.md`: Updated materializer and loader path references to `data/processed/train/`.

### Verification (RESULT — All Steps Pass)

- **Directory Existence:** `data/processed/train/` and `data/processed/train_old/` verified.
- **Canonical Dataset Integrity (`data/processed/train/`):**
  - 42,000 rows (7,000 real, 35,000 AI)
  - Schema: `image_rgb` ($256 \times 256 \times 3$ uint8) + `label_a` (int32)
  - Manifest: version `v2`, interpolation `INTER_AREA`, 0 errors
- **Archival Dataset Integrity (`data/processed/train_old/`):**
  - 42,000 rows, manifest interpolation `BILINEAR`, version `v1`
- **Active References Audit:** 0 active runtime references to `train_v1` or `train_v2` in `src/`.
- **Default Resolution Smoke Test:** `ProcessedTrainDataset()` resolves directly to `data/processed/train/`, yielding tensors of shape `[3, 256, 256]` float32 in `[0, 1]` with exact label alignment.
- **Raw Data Immutability:** 17 files, 7,509,031,418 bytes byte-for-byte unchanged.
- **Block 1 Regression Tests:** 23/23 PASS (`src/data/tests/run_tests.py`).
- **Forensic A–D Regression Tests:** 49/49 PASS (`src/forensics/tests/run_tests.py`).

---

## 2026-09-20 — Block 2 Phase 5: Branch E Forensic Features (JPEG / Compression Forensics) (COMPLETE)

### Purpose

Implemented and verified Block 2 — Branch E: JPEG / Compression-Artifact forensic feature extraction, introducing four candidate sub-branches:
1. `E1_DCT`: 8×8 block DCT basis fingerprints, zonal energy ratios, non-parametric distributions, and Benford SSD (10 candidate scalar features).
2. `E2_RESP`: Controlled multi-quality in-memory JPEG recompression response curves across $Q \in \{95, 90, 75, 60\}$ (8 candidate scalar features).
3. `E3_PHASE`: Compression-stable Fourier phase spectrum response under controlled JPEG recompression at $Q \in \{90, 75\}$ (4 candidate scalar features).
4. `E4_GRID`: Canonical $8 \times 8$ grid boundary step discontinuities vs. interior gradients (4 candidate scalar features).

Total unified Branch E candidate pool: exactly 26 scalar float features.

### Added

- `docs/research/BRANCH_E_JPEG_RESEARCH.md` — Complete scientific literature review, provenance map (Pontorno et al. ICIP 2024, Li et al. CVPR 2026, Mandala 2026, Grommelt et al. 2024, B-Free CVPR 2025), data representation corrections, and leakage controls.
- `src/forensics/branch_e/dct.py` — Vectorized 2D orthonormal 8×8 block DCT-II transform (`compute_block_dct`) extracting `dct_ac_mean_abs`, `dct_ac_energy`, `dct_ac_kurtosis`, `dct_sparsity_ratio`, `dct_low_freq_ratio`, `dct_mid_freq_ratio`, `dct_high_freq_ratio`, `dct_anisotropy`, `dct_benford_ssd`, `dct_block_var_mean`.
- `src/forensics/branch_e/recompression.py` — Controlled in-memory JPEG recompression (`compute_recompression_error_map`) extracting `ela_q95_mean`, `ela_q90_mean`, `ela_q75_mean`, `ela_q60_mean`, `ela_q90_energy`, `ela_slope_q90_q75`, `ela_ratio_q90_q75`, `ela_q90_gini`.
- `src/forensics/branch_e/phase_stability.py` — Phase spectrum stability module extracting `phase_corr_q90`, `phase_corr_q75`, `phase_diff_energy_q90`, `phase_hf_stability_q90`.
- `src/forensics/branch_e/grid.py` — Canonical grid boundary discontinuity module extracting `grid_h_ratio`, `grid_v_ratio`, `grid_strength`, `grid_anisotropy`.
- `src/forensics/branch_e/features.py` — Branch E composition layer unifying E1..E4 into a 26-feature dictionary.
- `src/forensics/branch_e/__init__.py` — Clean Branch E package API.
- `src/forensics/tests/test_branch_e_forensics.py` — 12 comprehensive unit tests covering contracts, shapes, determinism, constant/pathological image safety, pattern discrimination, real-sample smoke extraction, and ForensicPipeline integration.

### Modified

- `src/forensics/pipeline.py` — Registered `E`, `E_DCT`, `E_RESP`, `E_PHASE`, `E_GRID` in `ForensicPipeline`, enabling 5-branch multi-branch combination ($A + B + C\_LBP + D\_MFR + E = 111$ candidate features).
- `src/forensics/__init__.py` — Exported Branch E extractors and helpers.
- `src/forensics/tests/run_tests.py` — Master test runner updated to execute all 61 forensic tests across Branches A, B, C, D, and E.
- `src/forensics/tests/test_branch_a_frequency.py` — Removed obsolete `NotImplementedError` check on `"E"` now that Branch E is implemented.
- `docs/MODULE_MAP.md` — Updated module inventory and architectural specifications for Branch E.

### Scientific Data Representation & Leakage Controls

1. **Canonical Input Adherence (DEC-003, DEC-008):** Branch E operates solely on preprocessed RGB uint8 $256 \times 256$ images (`cv2.INTER_AREA`). Zero container headers, EXIF metadata, filenames, or raw quantization tables are read.
2. **Qualified Terminology:** Canonical floating-point DCT and $8 \times 8$ grid steps are explicitly documented as canonical-frame representations, not reconstructions of original camera JPEG streams.
3. **Symmetric Execution (DEC-006):** In-memory JPEG recompression is applied identically to Real and AI images using the same OpenCV codec.

### Verification (RESULT — All Suites Executed and Passing)

```
Block 2 — Forensic Feature Extraction & Pipeline Test Suite (61 tests)
======================================================================
  PASS  Branch A Frequency / Periodicity Tests (11/11)
  PASS  Branch B Wavelet Haar DWT Tests (11/11)
  PASS  Branch C Local Texture Tests (15/15)
  PASS  Branch D Residual / Noise Tests (12/12)
  PASS  Branch E JPEG & Compression Forensics Tests (12/12)
======================================================================
Result: 61 passed, 0 failed, 0 errors out of 61 tests (2.53s).
```

- **Branch A–D Invariance:** All existing tests for Branches A, B, C, and D remain 100% passing without mathematical changes.
- **Block 1 Regression Suite:** 23/23 tests PASS (`src/data/tests/run_tests.py`).
- **Real Defactify Sample Smoke Extraction:** Extracted 26 finite features from canonical dataset sample (`DefactifyDataset(split="train")[0]`).
- **Pipeline Orchestration:** Verified 5-branch candidate suite `ForensicPipeline(branches=["A", "B", "C_LBP", "D_MFR", "E"])` produces exactly 111 deterministic, finite scalar features.
- **Measured CPU Runtime:** Benchmark on $256 \times 256$ image: E1_DCT = 3.10 ms, E2_RESP = 9.06 ms, E3_PHASE = 5.83 ms, E4_GRID = 0.20 ms, Unified Branch E = 18.68 ms.
- **Raw Data Immutability:** `data/defactify/` remains untouched (17 files, 7,509,031,418 bytes).
- **Exit Code:** 0.

---

## 2026-10-02 — Block 2 Phase 5: Branch E Scientific & Code-Level Final Audit (COMPLETE)

Executed comprehensive second-pass scientific and code-level verification of Block 2 — Branch E (JPEG & Compression-Artifact Forensics) and reconciled project audit state.

### Audited & Verified Items

1. **Exact Feature Registry & Ordering (26 features):**
   - `E1_DCT` (10): `dct_ac_mean_abs`, `dct_ac_energy`, `dct_ac_kurtosis`, `dct_sparsity_ratio`, `dct_low_freq_ratio`, `dct_mid_freq_ratio`, `dct_high_freq_ratio`, `dct_anisotropy`, `dct_benford_ssd`, `dct_block_var_mean`.
   - `E2_RESP` (8): `ela_q95_mean`, `ela_q90_mean`, `ela_q75_mean`, `ela_q60_mean`, `ela_q90_energy`, `ela_slope_q90_q75`, `ela_ratio_q90_q75`, `ela_q90_gini`.
   - `E3_PHASE` (4): `phase_corr_q90`, `phase_corr_q75`, `phase_diff_energy_q90`, `phase_hf_stability_q90`.
   - `E4_GRID` (4): `grid_h_ratio`, `grid_v_ratio`, `grid_strength`, `grid_anisotropy`.
2. **Direct Extractor vs. ForensicPipeline Numerical Equivalence:** Verified bit-exact output ($\Delta = 0.0000000000e+00$) across all 26 features across 10 pathological and standard test inputs.
3. **A–D Regression & Isolation:** Confirmed candidate pools ($A=34, B=30, C\_LBP=16, D\_MFR=5, E=26 \to 111$ total) and bit-exact isolation ($\Delta = 0.0000000000e+00$ on A–D when E is added).
4. **Leakage & Symmetry Audit:** Verified image-only call chain (`ForensicPipeline` $\to$ `extract_branch_e_features` $\to$ sub-branches). No label, generator, split, path, EXIF, or container metadata is accessed. Recompression qualities are uniform ($Q \in \{95, 90, 75, 60\}$) regardless of image class.
5. **Degenerate & Pathological Robustness:** Verified 100% finite, deterministic outputs on 10 edge cases (all-zero, all-one, constant 0.5, near-zero 1e-6, dark 0.02, bright 0.98, random, Gaussian noise, single-pixel impulse, step edge). Zero NaNs, zero Infs.
6. **Documentation Corrections:** Updated `docs/research/BRANCH_E_JPEG_RESEARCH.md` to specify near-zero Fourier magnitude masking threshold ($|\mathcal{F}_{\text{clean}}| \ge 10^{-8}$) and safe fallback behavior. Updated `docs/BRANCH_E_AUDIT_STATE.MD` and `docs/BRANCH_E_JPEG.md`.

### Test Execution Results

- `src/forensics/tests/run_tests.py`: **61/61 PASS** (Branch A: 11, Branch B: 11, Branch C: 15, Branch D: 12, Branch E: 12).
- `src/data/tests/run_tests.py`: **23/23 PASS** (Block 1 Suites 1, 2, 3).
- **Total:** 84 / 84 tests PASS.
- **Raw Data Immutability:** 17 Parquet files, 7,509,031,418 bytes verified byte-exact.

---

## 2026-10-03 — Block 2: Branch F (Feature Analysis & Selection) Takeover, Audit, Verification, and Restructuring

### Completed
- **111-Feature Contract Verification:** Programmatically verified canonical candidate bank: A(34) + B(30) + C_LBP(16) + D_MFR(5) + E(26) = 111 total features with 0 duplicate names and deterministic ordering.
- **Audited & Verified 19 Analysis Artifacts:** Verified all 19 artifacts generated under `analysis/forensic_feature_analysis/` (validity stats, effective AUC, MI, Pearson/Spearman matrices, redundancy pairs, branch summaries, generator stability, compression sensitivity, mRMR rankings, budget subsets 8/16/32/64/111, LightGBM validation results, run metadata).
- **Leakage Controls Verified:** Confirmed train-only isolation for all relevance, correlation, and mRMR selection operations; generator labels (`Label_B`) used strictly as evaluation metadata; image-only input pipeline with zero metadata leakage; symmetric JPEG compression.
- **Restructured into Branch F Package:** Reorganized modular architecture under `src/forensics/branch_f/`:
  - `src/forensics/branch_f/registry.py` (`FeatureRegistry`)
  - `src/forensics/branch_f/analysis/` (`validity`, `relevance`, `redundancy`, `complementarity`, `generator_stability`, `compression_analysis`)
  - `src/forensics/branch_f/selection/` (`mrmr`, `validation`)
  - `src/forensics/branch_f/runner.py` (`FeatureAnalysisRunner`)
  - `src/forensics/branch_f/pipeline.py` (`BranchFPipeline`)
  - `src/forensics/branch_f/__init__.py`
- **Cleaned Legacy Directories:** Removed `src/forensics/analysis/` after restructuring to eliminate duplication.
- **Documentation Created:** Published `docs/research/BRANCH_F_FEATURE_ANALYSIS_AND_SELECTION.md` and updated `docs/MODULE_MAP.md`.

### Test Execution Results
- `src/data/tests/run_tests.py`: **23/23 PASS** (Block 1 Preprocessing, Loader, Materializer).
- `src/forensics/tests/run_tests.py`: **77/77 PASS** (Branch A: 11, Branch B: 11, Branch C: 15, Branch D: 12, Branch E: 12, Branch F: 16).
- **Total:** 100 / 100 tests PASS.
- **Exit Code:** 0.

---

## 2026-10-04 — Block 2 Persistent Forensic Dataset Materialization (Final)

### Stage

Block 2 — Forensic Feature Analysis: Persistent Dataset Output.

### Completed

- **Root Cause of Previous Partial Run Identified:** The previous agent invoked `materialize_forensic_dataset.py --max-samples 2000`, producing only 2,000 rows. The materializer itself was correct; the debug `--max-samples` flag was never removed for the production run.
- **Block 1 Source Dataset Confirmed:** 42,000 processed images confirmed via `data/processed/train/manifest.json` (`"total": 42000`). User prompt referred to 96,000, but the actual Block 1 output is 42,000 rows (7 raw Defactify files × 6,000 rows each).
- **Preflight Validation (100 samples):** Passed all checks — 111 features, branch counts 34/30/16/5/26, 0 NaN, 0 Inf, stable identity, exact registry match.
- **Full Production Materialization:** Ran `materialize_forensic_dataset.py --output-dir data/forensic_dataset --overwrite` (no sample cap) over all 42,000 Block 1 processed images. Completed in 1,315 seconds (~31 ms/img).
- **Persistent Dataset Created:** `data/forensic_dataset/` with:
  - `features.parquet` — 42,000 rows × 111 canonical forensic features + 11 metadata columns.
  - `feature_registry.csv` / `feature_registry.json` — explicit feature provenance (name → subbranch → branch).
  - `dataset_manifest.csv` — per-row image identity index.
  - `dataset_metadata.json` — summary statistics and file inventory.
  - `selected/features_{8,16,32,64,111}.parquet` — 5 Branch F budget views, each with all 42,000 rows.
  - `selected/selected_features_{8,16,32,64,111}.json` — corresponding feature selection manifests.
- **20 Mandatory Verification Checks:** All PASS.
  - Row count: 42,000 ✓
  - Feature count: 111 ✓
  - Branch counts: A=34, B=30, C_LBP=16, D_MFR=5, E=26 ✓
  - No duplicate feature names ✓
  - Feature names match FeatureRegistry exactly ✓
  - Identity stable (image_id = `train_XXXXXX`) ✓
  - label_a ∈ {0,1}, label_b ∈ {0..5} ✓
  - No metadata column in feature set ✓
  - Class distribution: real=7,000, AI=35,000 ✓
  - 0 NaN, 0 Inf ✓
  - All 5 selected views: 42,000 rows, correct feature counts, manifests valid ✓
- **New Test Suite:** `src/forensics/tests/test_forensic_dataset.py` — 12 tests covering the above requirements.
- **Test Runner Updated:** `src/forensics/tests/run_tests.py` now includes `TestForensicDataset`.

### File Sizes

| File | Size |
|---|---|
| `data/forensic_dataset/features.parquet` | 25.88 MB |
| `data/forensic_dataset/selected/features_8.parquet` | 2.87 MB |
| `data/forensic_dataset/selected/features_16.parquet` | 4.52 MB |
| `data/forensic_dataset/selected/features_32.parquet` | 7.75 MB |
| `data/forensic_dataset/selected/features_64.parquet` | 14.69 MB |
| `data/forensic_dataset/selected/features_111.parquet` | 25.80 MB |
| Total `data/forensic_dataset/` | 84 MB |

### Test Execution Results

- `src/data/tests/run_tests.py`: **23/23 PASS** (Block 1 — unchanged).
- `src/forensics/tests/run_tests.py`: **89/89 PASS** (Branch A: 11, Branch B: 11, Branch C: 15, Branch D: 12, Branch E: 12, Branch F: 16, Forensic Dataset: 12).
- **Total:** 112 / 112 tests PASS.
- **Exit Code:** 0.

### Leakage Controls

- Metadata columns (`image_id`, `source_path`, `generator_name`, `caption`, etc.) are physically separated from the 111-feature model input matrix.
- No metadata field enters any feature column.
- Generator identity retained only for audit/evaluation; not exposed to the feature extractor.

### Block Boundary

Block 2 forensic pipeline is complete. `data/forensic_dataset/` is the persistent handoff artifact for Block 3. Block 3 models consume this dataset via `ForensicDataset` in `src/forensics/dataset.py` without importing or re-executing any feature extraction code.

---

## 2026-11-13 — Block 2 Phase 6: RGB Pipeline Implementation & Branch B Pilot Checkpoint (COMPLETE)

### Purpose

Implemented the Block 2 RGB spatial analysis pipeline specified in `docs/RGB_PIPELINE.md`:
1. **Branch A (Lab Local Correlation Maps):** Measures inter-channel local Pearson correlations ($L \leftrightarrow a$, $L \leftrightarrow b$, $a \leftrightarrow b$) over sliding $7 \times 7$ windows (CHROMA-inspired).
2. **Branch B (Noise Quantization Probe):** Implemented the core probe with incremental replica accumulation and deterministic per-sample seeding. Executed the mandatory 100-image pilot across Real and 5 AI generators.
3. **Branch C (Final Representation Validation):** Quality control suite validating structural properties, numerical ranges, NaN/Inf absence, 1:1 Block 1 sample ID alignment, and read-after-write verification.
4. **Integration & Readers:** `RGBPipeline` orchestrator, `RGBDataset` reader for Block 3 ablations A–D, and `materialize_rgb_representations` engine under `data/rgb/`.

### Added

- `src/rgb/__init__.py` — Package root exports.
- `src/rgb/branch_a_lab/color_conversion.py` — Canonical RGB -> CIE Lab conversion using OpenCV (`cv2.cvtColor`, `cv2.COLOR_RGB2LAB`) in continuous float32.
- `src/rgb/branch_a_lab/correlation.py` — Vectorized 7×7 sliding window Pearson correlation map computation via `torch.nn.functional.unfold` with reflect padding ($p=3$) and zero-variance protection.
- `src/rgb/branch_a_lab/features.py` — Branch A composition layer (`extract_branch_a_lab_maps`).
- `src/rgb/branch_a_lab/__init__.py` — Clean Branch A API.
- `src/rgb/branch_b_nqp/probe.py` — Pure PyTorch NQP probe with incremental replica accumulation ($R=50$), $\sigma=0.10$, integer clipping $[0, 255]$, and deterministic seed derivation.
- `src/rgb/branch_b_nqp/pilot.py` — Mandatory 100-image NQP pilot runner and reporting module.
- `src/rgb/branch_b_nqp/__init__.py` — Clean Branch B API.
- `src/rgb/branch_c_validation/validator.py` — Quality control validation module.
- `src/rgb/branch_c_validation/reporter.py` — Validation report generator.
- `src/rgb/branch_c_validation/__init__.py` — Clean Branch C API.
- `src/rgb/pipeline.py` — Unified RGB orchestrator.
- `src/rgb/dataset.py` — Decoupled PyTorch dataset reader for Block 3 ablations (A: RGB, B: RGB+Lab, C: RGB+NQP, D: RGB+Lab+NQP).
- `src/rgb/materializer.py` — Storage materialization engine writing derived maps to `data/rgb/`.
- `src/rgb/README.md` — Comprehensive documentation and usage guide.
- `src/rgb/tests/test_branch_a_lab.py` — 7 tests (Branch A).
- `src/rgb/tests/test_branch_b_nqp.py` — 6 tests (Branch B).
- `src/rgb/tests/test_branch_c_validation.py` — 5 tests (Branch C).
- `src/rgb/tests/run_tests.py` — Master test runner for RGB pipeline.

### Pilot Findings & Mandatory Checkpoint (RESULT)

Executed the mandatory 100-image pilot (`analysis/rgb_nqp_pilot/pilot_report.json`) across 100 stratified training samples (20 Real, 16 SD2.1, 16 SDXL, 16 SD3, 16 DALL-E3, 16 Midjourney):
- **Total scalars evaluated:** 19,660,800
- **Nonzero scalar count:** 513
- **Nonzero scalar fraction:** **0.002609%**
- **Nonzero pixel fraction:** **0.007828%**
- **Mean absolute residual:** **0.00000052**
- **Max absolute residual:** 0.020004
- **Unique residual values:** 7 ($-0.02, 0.0, +0.02$)
- **Repeatability verified:** Bit-exact ($\Delta = 0.0$)
- **Empirical Confirmation:** Confirms the mathematical degeneracy risk identified in `docs/RGB_PIPELINE.md`: On exact integer-quantized uint8 pixel data ($I \in \{0 \dots 255\}$), adding Gaussian noise with $\sigma = 0.10$ produces an integer rounding flip with probability $\approx 5.7 \times 10^{-7}$. Across 50 replicas, $>99.997\%$ of pixel values remain unchanged.
- **Checkpoint Action:** Full materialization of Branch B is strictly halted pending resolution of the intensity/noise convention with the user.

### Test Execution Results

- `src/data/tests/run_tests.py`: **23/23 PASS** (Block 1).
- `src/forensics/tests/run_tests.py`: **89/89 PASS** (Block 2 Forensics).
- `src/rgb/tests/run_tests.py`: **18/18 PASS** (Block 2 RGB).
- **Total Repository Test Suite:** **130/130 PASS** (exit code 0).

---

## 2026-11-14 — Finalization of RGB Pipeline Branch B (DEC-015)

### Purpose

Finalized the RGB spatial representation pipeline for Branch B following the completion of the 100-image screening harness (Stage 1), mathematical/implementation audit of B2 clipping equivalence, and comparative analysis (Stage 2).

### Implemented & Changed

1. **Active Branch B Implementation (`src/rgb/branch_b_nqp/pid.py`):**
   - Implemented Projected Inversion Dynamics (PiD) with ITU-R BT.601 conversion matrix $M_{\text{YUV}}$, scaling factor $s=0.2$, integer rounding in YUV space, Figure 2 inverse matrix $M_{\text{RGB}}$ with $1/s$ scaling, and integer rounding/clipping in RGB space.
   - Computes signed float32 residual $\Delta = x - \hat{x} \in [-255, 255]$ with shape `[3, 256, 256]`.
   - Exposes `compute_pid_residual` and `compute_branch_b_residual`.
2. **Integration into RGB Pipeline (`src/rgb/pipeline.py`):**
   - Dispatches Branch B to `compute_pid_residual(image, s=0.2)`. Excluded NQP execution from the active extraction path.
   - Returns representation dictionary with `branch_b_map`, `pid_map`, and backward-compatible alias `nqp_map`.
3. **Dataset Reader & Materializer Updates (`src/rgb/dataset.py`, `src/rgb/materializer.py`):**
   - `RGBDataset` and `materialize_rgb_representations` updated to use PiD YUV $s=0.2$ under directory `data/rgb/branch_b_pid/`.
   - Manifest contains `branch_b_map_path`, `pid_map_path`, and `nqp_map_path`.
4. **Validation Suite (`src/rgb/branch_c_validation/validator.py`):**
   - Added `validate_branch_b_map` checking shape `[3, 256, 256]`, 0 NaNs/Infs, valid range $[-255, 255]$, and non-degeneracy.
   - Aliased `validate_pid_map` and `validate_nqp_map`.
5. **Research Retention:**
   - Preserved NQP probe (`src/rgb/branch_b_nqp/probe.py`), pilot (`src/rgb/branch_b_nqp/pilot.py`), and isolated screening harness (`analysis/branch_b_screening/`) as research-only artifacts for reproducibility.
6. **Decisions & Documentation:**
   - Recorded **DEC-015** in `DECISIONS.md`.
   - Updated `PROJECT.md`, `docs/RGB_PIPELINE.md`, `docs/MODULE_MAP.md`, and `src/rgb/README.md`.

### Test Execution Results

- `src/rgb/tests/run_tests.py`: **22/22 PASS** (0 failures, 0 errors, 4 new tests covering PiD contract, determinism, non-degeneracy, and pipeline integration).
- `src/forensics/tests/run_tests.py`: **89/89 PASS**.
- `src/data/tests/run_tests.py`: **23/23 PASS**.
- **Total Repository Test Suite:** **134/134 PASS** (exit code 0).

---

## 2026-11-26 — Finalization of RGB Pipeline for On-The-Fly Feature Extraction

### Purpose

Finalized the Block 2 RGB pipeline to operate exclusively via on-the-fly feature extraction directly from Block 1 preprocessed images during data loading, enforcing zero image duplication and preventing unnecessary disk materialization.

### Implemented & Changed

1. **Reconstruction Clipping (`src/rgb/branch_b_nqp/pid.py`):**
   - Added explicit `torch.clamp(torch.round(rgb_reconstructed), 0.0, 255.0)` to `x_hat`.
   - Signed residual $\Delta = x - \hat{x}$ strictly maintained.
   - Clarified ITU-R BT.601 full-range YCbCr color-space terminology while maintaining backward-compatible identifiers.
2. **Type Hints & Imports (`src/rgb/pipeline.py`, `src/rgb/materializer.py`):**
   - Added `Any` import to `pipeline.py`; added `Sequence` import to `materializer.py`. Introspection (`typing.get_type_hints`) verified passing.
3. **RGBDataset On-The-Fly Primary Mode (`src/rgb/dataset.py`):**
   - Changed `rgb_dir` default to `None`. Removed filesystem lookups for derived datasets.
   - Implemented lazy, picklable ParquetFile handle management (`__getstate__`/`__setstate__`) resolving Python 3.14+ `forkserver` worker serialization.
   - Verified on-the-fly extraction across all four ablation configurations (Mode A: 3 channels, Mode B: 6 channels, Mode C: 6 channels, Mode D: 9 channels).
4. **Offline Cache Demarcation (`src/rgb/materializer.py`):**
   - Retained strictly as an optional offline caching utility (`data/rgb_cache/`), never invoked by the normal training path.
   - Zero redundant image datasets or cached feature files created on disk.
5. **Testing & Benchmarks (`src/rgb/tests/test_dataset.py`, `src/rgb/tests/benchmark_dataloader.py`):**
   - Created dedicated `TestRGBDataset` suite (8 tests) covering selective branch execution, shapes, channel ordering, dictionary output, determinism, and 42k index alignment.
   - Registered `TestRGBDataset` in `src/rgb/tests/run_tests.py` (total 30 tests).
   - Created `benchmark_dataloader.py` measuring DataLoader throughput and identifying Branch A as the primary compute bottleneck (~24 ms vs ~0.36 ms for Branch B).

### Test Execution Results

- `src/rgb/tests/run_tests.py`: **30/30 PASS** (0 failures, 0 errors in 1.97s).
- `src/forensics/tests/run_tests.py`: **89/89 PASS** (0 failures, 0 errors in 10.47s).
- `src/data/tests/run_tests.py`: **23/23 PASS** (0 failures, 0 errors in 5.5s).
- **Total Repository Test Suite:** **142/142 PASS** (exit code 0).






---

## 2026-12-06 — Comprehensive Project Documentation and Architecture Synchronization

### Purpose
Synchronized all project documentation, architecture specifications, model matrices, experimental contracts, and status trackers with the current local implementation (`src/ae/`, `src/experiments/`, `src/training/`, `src/fusion/`, `src/evaluation/`, `src/*/train_run.py`, `src/*/test_run.py`) and finalized decisions.

### Documentation Added & Updated
- **Created [`docs/AE_PIPELINE.md`](docs/AE_PIPELINE.md):** Full technical specification for the Dual Pixel CAE, Frozen MobileNetV3 Feature AE, Hybrid AE v2, independent training, log-ratio scoring, 3-way validation split, and fusion interface, including a Mermaid architecture diagram.
- **Updated [`DECISIONS.md`](DECISIONS.md):** Added **DEC-016** recording the finalized removal of `MobileNetV3-Large` from the active RGB CNN experiment matrix (while clarifying its separate use as a frozen feature-extraction backbone in `src/ae/feature_extractor.py` and noting the pending registry cleanup in `src/experiments/registry.py`).
- **Updated [`README.md`](README.md) & [`PROJECT.md`](PROJECT.md):** Updated to reflect the four-block architecture, three independent Block 2 pathways (Forensics, RGB on-the-fly, AE data interface), Block 3/4 implementation status, 44/44 completed Forensics validation runs, the interrupted first full-scale RGB run (`rgb_mobilenet_v3_small_mode_A_r256_f100`), and pending test/AE/fusion runs.
- **Updated Architecture & Pipeline Docs:** Synchronized [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (with updated Mermaid diagram), [`docs/BLOCK_2_DUAL_PIPELINE.md`](docs/BLOCK_2_DUAL_PIPELINE.md), [`docs/RGB_PIPELINE.md`](docs/RGB_PIPELINE.md), [`docs/FORENSIC_PIPELINE.md`](docs/FORENSIC_PIPELINE.md), [`docs/BLOCK_3_MODELS.md`](docs/BLOCK_3_MODELS.md), [`docs/BLOCK_4_EVALUATION.md`](docs/BLOCK_4_EVALUATION.md), [`docs/EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md), [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md), [`docs/MODULE_MAP.md`](docs/MODULE_MAP.md), [`docs/TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md), and [`docs/README.md`](docs/README.md).

---

## 2026-12-06 — Training Data-Loading Fix: Row-Group Cache + Block-Shuffled Sampler (39.8× I/O Speedup)

### Problem (PROBLEM)

Full-scale RGB training ran at ~2,820 s (47 min) per epoch (~124 ms/image data
loading), producing ~9-hour training runs. The GPU sat idle (`nvml_gpu_util_pct: 0.0`).

**Root cause (measured):** every per-image read called
`pf.read_row_group(rg_idx, columns=[...])` + `to_pylist()` to extract ONE image,
decoding the entire row group (500 rows, ~85 MB compressed / ~98 MB decoded) and
discarding 499 rows. With `shuffle=True` no read was ever reused. Measured cost:
109–124 ms/image vs ~0.55 ms/image amortized — a ~60× I/O amplification.

### Fix (FIX)

1. **Row-group cache + single-row reads** (`src/data/parquet_rows.py`, NEW):
   `read_row_value(pf, rg_idx, column, row)` caches the decoded Arrow column
   (2 row groups per worker process) and returns one row's value. All per-sample
   read paths now route through it:
   - `src/rgb/dataset.py` (`RGBDataset._load_original_rgb`)
   - `src/data/split_dataset.py` (`SplitImageDataset._load_canonical_rgb_uint8`)
   - `src/ae/dataset.py` (`AEDataset._load_tensor`)
   - `src/data/loader.py` (`DefactifyDataset.__getitem__`)
   - `src/data/processed_loader.py` (`ProcessedTrainDataset.__getitem__`)
2. **Block-shuffled sampler** (`GroupShuffledSampler` in `src/data/parquet_rows.py`):
   shuffled training loaders now draw consecutive indices from the same Parquet
   row group so the cache hits. Wired into `src/rgb/train_run.py`,
   `src/ae/train_run.py` (`_make_bounded_loader`), `src/data/split_dataset.py`
   (`create_dataloader`), and `src/ae/loader.py` (`create_ae_loader`).
   Non-Parquet datasets (e.g. `TensorDataset`) fall back to normal global shuffle.
3. **`persistent_workers=True`** in the same loader factories (workers and their
   caches now survive across epochs).

**Methodology note:** the per-epoch sample set is identical and batches remain
label-mixed (verified: all 84 training row groups contain both classes), but batch
composition now follows row-group blocks instead of a fully global shuffle.
Feature values, splits, preprocessing, and evaluation are unchanged.

### Verification (RESULT — all suites executed)

- `src/data/tests/run_tests.py`: **23/23 PASS**
- `src/rgb/tests/run_tests.py`: **30/30 PASS**
- `src/forensics/tests/run_tests.py`: **89/89 PASS**
- `src/ae/tests/test_dataset.py`: **11/11 PASS**
- `tests/test_experiment_framework.py`: **13/13 PASS** (covers non-Parquet fallback)
- `tests/test_forensic_train_run.py`: **10/10 PASS**
- Data values byte-identical before/after (SHA-256 fingerprints of fixed-index
  samples match exactly, modes A and B).

**Benchmark (RESULT)** — 2,000-image train subset, batch 16, 2 workers, shuffle on
(this machine; run sizes make the observed epoch times):

| Loader config | Mode A (RGB only) | Mode B (RGB + Lab maps) |
|---|---|---|
| Before (global shuffle, no cache) | 127.2 s → **63.6 ms/img** | 198.9 s → **99.4 ms/img** |
| Cache only (global shuffle) | 58.9 s → 29.5 ms/img | 132.9 s → 66.4 ms/img |
| Cache + block sampler + persistent workers | 3.2 s → **1.6 ms/img** | 73.6 s → **36.8 ms/img** |
| **Speedup** | **39.8×** | **2.7×** |

Projected full RGB epoch (45,600 images): mode A ~48 min → **~1.2 min**; 30 epochs
≈ 23.5 h → **~37 min**. Mode B/D remain CPU-bound on the per-image Lab correlation
extraction (~35 ms/img); that is now the dominant cost and is unchanged by design
(DEC-014 on-the-fly extraction).

---

## 2026-12-06 — Validation-Results Consistency Fix (P1) + Critical Feature-Column Permutation Bug (P5 Root Cause) + Shared Feature Caching (P2/P3/P4)

### PROBLEM (critical, verified — P5 root cause)

`forensic_validation_r256_all111.npz` stores its 9,000x111 feature matrix in
`selected_features_111.json` (manifest) order — the order its writer
(`load_or_extract_forensic_split` with `{"budget": 111}`) actually used — but
`forensic_validation_r256_all111.json` claims registry order and
`_load_canonical_validation_all111` sliced columns through registry-order
indices. Verified empirically against 13 independently-extracted subset caches:
0/85 columns matched at the claimed index; 85/85 matched at manifest indices.
Consequence: **X_tr (by-name, correct) and X_va (permuted) had different column
semantics in every forensic experiment.** This explains the observed
degeneration: LightGBM early stopping saw unrelated eval features
(`best_iteration_=1`, 1 tree, 5 unique validation scores, val logloss minimized
at iteration 1 at class-prior level 0.4545 then rising), validation AUC 0.4144
(below chance), and `optimizer_steps: 1` in training histories (a counting
convention — `best_iteration_` — not a training-loop failure; LightGBM sanity
smoke on synthetic signal trains normally: AUC 0.97, 83 trees).

### Fixed

- `_load_canonical_validation_all111` now maps names through the cache's TRUE
  column order: the new explicit `column_features` key when present, else the
  legacy writer's order (`resolve_forensic_feature_names({"budget": 111})`).
  The JSON writer now records `column_features` truthfully. Legacy cache files
  are preserved unchanged. Regression tests pin the legacy mislabel case.
  Verified: fixed slicing equals ground-truth manifest-order slicing exactly.

### PROBLEM (P1, verified) and FIX

`validation_results.json` mixed two score sources and two populations: metrics
were overwritten from `threshold_sel` (2,700 samples) while `per_generator` /
`real_vs_ai` were computed on full validation (9,000) with a different score
array (e.g. `forensic_lgb_small_b111_r256_f100`: JSON threshold 0.8539 with
tp=497 while its parquet max score is 0.8405, which makes tp=0).

- New `src/evaluation/validation_results.py`: all metric groups derive from ONE
  canonical prediction table; the frozen threshold is selected exclusively on
  the threshold-selection population identified by exact sample IDs; full-
  validation and threshold-selection metrics are preserved separately in
  `metric_groups`, each recording partition name, sample count, and sample-ID
  hash; per-generator records are tagged with their evaluation population.
  Backward-compatible keys (`frozen_threshold`, `metrics`, `per_generator`)
  retained. `verify_results_consistent()` re-derives every metric from its own
  population.
- `src/forensics/train_run.py` / `src/rgb/train_run.py` / `evaluator.py`:
  partial dict-overwrite removed; both pipelines build results through the
  builder from the same `validation_predictions.parquet` table.
- New `tests/test_validation_results_consistency.py` (13 tests), incl. a
  regression on the real `lgb_small` parquet.

### Changed (P2/P3/P4 — performance, value-neutral)

- `load_or_extract_forensic_split` now serves any forensic feature subset by
  column-slicing a shared `forensic_{split}_r{res}_all111` cache (created
  atomically on first extraction for validation/test at 256px, with truthful
  `column_features`). This removes per-experiment 9k-image re-extraction from
  the evaluator path (P2) and pre-creates the 45k test cache on first test
  extraction (P3).
- RESULT: shared-cache slicing is **bit-exact** against all 13 existing
  independently-extracted subset caches (X and y). Measured: 9,000-row slice
  0.06-0.16 s vs ~387 s re-extraction (~2,400x+).
- P4: RGB validation now runs a single inference pass (was two full passes);
  the same table feeds metrics and the saved parquet.

### Consequence / pending decision

All 44 existing forensic experiments were produced with permuted validation
features: their validation metrics, saved validation scores, and early-stopped
boosters are unreliable and require re-evaluation (and for tabular models,
re-training) after this fix. Existing artifacts are preserved untouched;
regenerated results are written only to `outputs/reconciled/<experiment_id>/
validation_results_v2.json` (batch run pending explicit approval).

---

## 2026-12-06 — Phase 2: Forensics Experiment Redesign (LightGBM Removal, Fraction Redesign) + Train-Only PCA Dimensionality Reduction

### Changed (registry redesign — future generation only)

- **LightGBM removed from future experiment generation**: zero LightGBM configs
  in `build_default_registry()`; `SUPPORTED_FORENSIC_MODELS` no longer accepts
  `lightgbm` for new training runs; `ExperimentConfig.model_architecture`
  default changed to `xgboost`. Historical LightGBM artifacts, checkpoints and
  their loading code (`LightGBMClassifierWrapper`, `build_model` branch,
  evaluator/test-runner paths) are preserved and covered by regression tests —
  old checkpoints still load, unpickle, and score.
- **Data-fraction redesign** (forensics only): 10% and 25% fraction experiments
  removed from the future matrix; f50/f75 retained with the three retained
  tabular families; no f100 duplicates (f100 exists in `forensic_budgets`).
  `SUPPORTED_TRAIN_FRACTIONS` and split/sampling methodology unchanged.
- RGB and AE matrices untouched (per scope).

### Added (PCA study)

- `src/training/feature_pca.py`: train-only scaler+PCA for forensic feature
  branches. Scaler and PCA are fit on TRAIN data only (verified by test: one
  fit call, train rows only); validation/test are transformed with the exact
  persisted fit objects; deterministic (`svd_solver="full"`); fit artifacts
  persist scaler+PCA+full metadata (original feature count, retained component
  count, explained variance ratio, cumulative explained variance,
  transformation configuration); transformed matrices are cached per
  (fit key, split) and reused across models only after exact sample-ID/label
  alignment validation. Source columns are name-aligned (Phase 1 ordering fix
  reused; ordering regression tests added).
- `src/forensics/train_run.py` / `src/evaluation/evaluator.py`: PCA feature
  representations `{"branches"|"budget", "pca": {"n_components": k}}`;
  prediction interface unchanged; test evaluation applies the persisted
  train-fitted transform.
- Registry groups `forensic_branches` (16 non-PCA baselines: 8 branch
  representations x {XGBoost, LogReg}) and `forensic_pca` (36: 9
  representations x 2 component counts x {XGBoost, LogReg}). Component rule:
  k50 = max(2, d//2), k75 = max(3, (3d)//4) — valid (k < d), deduplicated,
  2 configs per representation.
- `outputs/experiments/HISTORICAL_UNRELIABLE.json`: the 44 historical forensic
  experiments marked UNRELIABLE_FOR_PERFORMANCE_COMPARISON (Phase 1
  feature-ordering defect). Artifacts preserved; no retraining; regeneration
  command still requires explicit user approval.
- Tests: `tests/test_pca_features.py` (13), `tests/test_registry_redesign.py`
  (12), incl. train-only-fit spy, determinism, persistence round-trip, cache
  reuse without refit, alignment refusal, name-order regression class, and
  historical LightGBM inspectability.

### Note

The PCA experiment matrix is PROPOSED and awaits user approval before any
full-scale run. No training or full-scale evaluation was executed in this
phase.

---

## 2026-12-06 — Pixel-Only Input Contract Enforced Across All Three Pipelines

### FACT (audit result)

- All three pipelines were already structurally pixel-only at model input:
  Block 1 materialization stores headerless raw RGB bytes (schema is exactly
  `image_rgb` + `label_a`; `label_b` kept in audit manifest only, `caption`
  excluded); every forensic branch extractor takes only the canonical
  `[3, 256, 256]` tensor; Branch E uses in-memory `cv2.imencode`/`imdecode`
  recompression (no EXIF, quantization-table, file-size or container access —
  verified by AST scan); RGB models consume the canonical tensor + pixel-derived
  maps; AE pixel/feature models and MobileNetV3 take `[B, 3, H, W]` tensors;
  AE fusion inputs are 6 model-derived error/score columns only.
- The contract was implicit (schema discipline) with no runtime enforcement.

### Added

- `src/data/pixel_input_contract.py`: pixel-only input contract — non-pixel
  denylist (dimensions, aspect, resolution, file size, EXIF/camera/timestamps,
  filenames/paths, IDs, generator names, labels), `assert_pixel_only_*`
  guards, feature-schema fingerprint + `verify_cache_schema` (stale /
  incompatible cache detection), `verify_canonical_preprocessing` (all
  pipelines share centered-square-crop + INTER_AREA + 256x256 RGB uint8).

### Changed (guards wired; no feature definitions, models, splits or preprocessing changed)

- `src/forensics/dataset.py`: feature-matrix names validated against the
  contract at construction.
- `src/forensics/train_run.py::validate_feature_matrices`: name guard before
  training.
- `src/training/forensic_features.py`: shared all111 caches are written with a
  `schema_fingerprint`; loads verify it (mismatch raises; legacy unstamped
  caches accepted after name verification — no regeneration required because
  no feature definition changed).
- `src/training/feature_pca.py::fit_pca_transformer`: input names validated.
- `src/ae/fusion.py::transform_fusion_features`: fusion columns validated.

### Note (documented distinction)

- Metadata exclusion does NOT eliminate visual artifacts caused by original
  image dimensions or resampling history (center-crop + resize leaves
  generator-specific resampling signatures in the pixels). Those are
  pixel-derived signals — a dataset shortcut risk (see Phase 4 diagnostics),
  not metadata leakage — and are intentionally not removed by this change.

### Tests

- `tests/test_pixel_input_contract.py`: 22 tests covering the 8 required areas
  (metadata invariance, filename/path invariance, dimension/file-size
  exclusion, ID/generator exclusion, all-pipelines contract, Branch E
  encoded-metadata freedom, sample alignment round-trip, cache invalidation).
  Full battery green: 280/280 (23 data + 89 forensics + 30 RGB + 28 AE + 110
  tests-modules incl. the 22 new).

---

## 2026-12-06 — Phase 5: 10-Minute Pixel-Shortcut Geometry Sensitivity Diagnostic (COMPLETE)

Controlled A/B diagnostic on 100 validation images (50 real / 50 AI, 10 per AI
generator family, seed 42) measuring whether existing detectors depend on
visual traces of original resolution, aspect ratio and center cropping.
Artifacts: `outputs/phase5_geometry_diagnostic/` (report: `report.md`).

### Conditions

- A: canonical Block 1 preprocessing (production `preprocess()`, DEC-008).
- B (diagnostic only): full content + aspect ratio preserved, symmetric
  constant neutral gray (128,128,128) padding to square, `cv2.INTER_AREA`
  256×256. No metadata enters any model input (pixel-only contract guard
  passed). FACT: conditions are pixel-identical for square originals
  (50 AI + 4 real); the 46 non-square originals (all real) change strongly.

### Pipelines run (existing checkpoints, read-only, no refit/retrain)

- Forensics: `forensic_mlp_small_b111_r256_f100`,
  `forensic_xgb_default_b111_pca83_r256_f100`,
  `forensic_logreg_default_b111_pca83_r256_f100` (post-fix
  `outputs/benchmark_phase3/` checkpoints; shared persisted PCA fit 83/111
  loaded read-only). The 44 historical forensic experiments were excluded
  (HISTORICAL_UNRELIABLE).
- RGB: `rgb_mobilenet_v3_small_mode_A_r256_f100` (partially trained,
  interrupted run; indicative only).
- AE pixel CAE / MobileNetV3-hybrid AE v2: **not runnable — no trained
  checkpoints exist**; reported as incomplete.

### RESULT

- Geometry-preserving preprocessing reduced measured classification for every
  detector (ROC-AUC A→B): MLP 0.990→0.973, XGB-PCA83 0.978→0.945,
  LogReg-PCA83 0.906→0.796, RGB MobileNetV3 0.915→0.724.
- All score changes occur on non-square (real) images: mean signed Δ real
  +0.17..+0.32 (toward AI), AI scores identical (square originals coincide).
  Prediction flips 8..20 per 100, all real→AI. Real recall drops, e.g. RGB
  0.72→0.32.
- Feature sensitivity: forensic 111-d mean per-image L2 Δ 17.9 (real 35.8,
  AI 0.0); largest train-σ shifts in wavelet entropy (LL3_entropy ~1.5σ),
  LBP and DCT kurtosis; PCA-83 space mean L2 Δ 6.5; RGB 576-d embedding
  cosine similarity 0.38 (real) vs 1.0 (AI).

### INTERPRETATION (shortcut risk confirmed)

Detectors use the crop-resize signature as a "real" cue (97.5% of real images
are non-square and get center-cropped + anisotropically resampled; AI images
are square and untouched). Removing that geometry signature shifts real images
toward AI scores in all pipelines — including pure forensic features — i.e.
part of current performance rests on preprocessing/resampling artifacts
(pixel-derived dataset shortcut), exactly the sensitivity this diagnostic was
designed to detect.

### Verification

100 identical IDs/labels in both conditions; validation split only; all
prediction files complete and aligned; SHA-256 of all checkpoints and PCA fit
artifacts unchanged (no retraining/refit); reproducible from
`config.json` + `sample_manifest.csv` + `run_geometry_diagnostic.py`; total
runtime 7 s (target 600 s / limit 720 s). No production code, checkpoints,
caches or historical results were modified.

---

## 2026-12-06 — Phase 7/8/9 Completion and Documentation Synchronization

### Completed

- **Phase 7:** all **75/75** forensic experiments evaluated on the complete
  45,000-image test split with frozen `threshold_sel_2700` thresholds. Mean
  test ROC-AUC 0.8488, median 0.8824; top three are MLP-small (0.9616),
  MLP-large (0.9609) and XGBoost-PCA83 (0.9496).
- **Phase 8:** independently reproduced the three leading checkpoints on all
  42,000 training rows; zero metric discrepancies. Training population hash
  `1c88eebe884096e2`.
- **Phase 9:** read-only training-dynamics, generalisation, threshold,
  error-complementarity and documentation audit
  (`outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md`).

### Findings

- MLP-small shows no strong optimisation overfitting in the recorded curves;
  MLP-large overfits mildly after epoch 28 (validation loss rises while train
  loss falls) and relies on the best-loss checkpoint; XGBoost-PCA83 shows no
  validation-loss overfitting (early stopping never triggered, best iteration
  299 of 300).
- The validation-to-test degradation is dominated by class-conditional score
  shift and generator-specific difficulty, not by threshold choice. The
  retrospective test-oracle threshold would recover only 0.0016–0.0068 balanced
  accuracy.
- MLP-small is the leading balanced candidate; MLP-large is the lower-FP
  alternative. No unseen-generator generalisation has been demonstrated, and
  the test split has now been used comparatively, so it is no longer a clean
  confirmatory set.
- XGBoost's persisted training history is a one-row pseudo-epoch with
  `train_loss=NaN` and `best_epoch=0` despite 300 trees; this is a reporting
  defect, not a different selected model.

### Documentation

- Corrected stale 44/44 counts and pending-test statements in `README.md`,
  `PROJECT.md`, `docs/PROJECT_STATUS.md`, `docs/ARCHITECTURE.md`,
  `docs/BLOCK_3_MODELS.md`, `docs/BLOCK_4_EVALUATION.md`,
  `docs/FORENSIC_PIPELINE.md`, `docs/MODULE_MAP.md` and `docs/README.md`.
- Added Phase 7 and Phase 9 report links to the documentation index.
- No historical report, source file, config, checkpoint, threshold, dataset or
  prediction table was modified.

### Recovery verification and corrections

- Independent recovery verified no Phase 9 process remained; all JSON/CSV
  outputs parse, all plots pass image integrity checks, and the 35-entry
  manifest (excluding itself) matches every listed file by size and SHA-256.
- Clarified in the Phase 9 report and `statistical_comparison_method.json`
  that the AUC comparison is an exploratory image-level paired, class-stratified
  bootstrap; its sign-tail quantity is not a null-calibrated p-value, no
  multiple-comparison adjustment was applied, and a CI crossing zero does not
  establish equivalence. Added test accuracy separately to the candidate table.
- Corrected active-vs-legacy LightGBM and registered-fraction wording in
  `README.md`, `PROJECT.md`, `docs/ARCHITECTURE.md`, `docs/BLOCK_3_MODELS.md`,
  `docs/FORENSIC_PIPELINE.md`, and `docs/EXPERIMENTAL_PROTOCOL.md`; clarified
  active-model diagrams to match the 75-config registry.

---

## 2026-12-06 — Phase 10 Training-History Audit (COMPLETE)

### Scope and method

- Completed a read-only evidence inventory of **123 root-qualified run
  directories**: 75 Phase 6, 44 historical runs flagged unreliable, 3 separate
  Phase 3 benchmark runs, and 1 partial RGB run. Repeated experiment IDs remain
  distinct by artifact root.
- Preserved all saved history JSON records and recovered per-round estimator
  curves from checkpoint metadata when present. One-row tree wrapper summaries
  remain labeled pseudo-epochs; Logistic Regression records remain C candidates.
- Extracted saved train/validation/test split metrics and per-generator tables;
  linked existing prediction artifacts by path without copying or rescoring.
  Phase 7 test results are descriptive only and were not used for selection.
- No training, inference, threshold changes, metric recomputation, or changes to
  historical experiment artifacts were made.

### Deliverables and verification

- Added the eight requested deliverables under
  `outputs/phase10_training_history_audit_v1/`: run inventory, epoch/round
  history, actual configurations, split metrics, per-generator metrics,
  training-dynamics analysis, missing-data report, and integrity manifest.
- Coverage: **15,894** history records (15,487 boosting rounds), **278** saved
  split-metric rows (200 validation, 75 test, 3 train), and **1,725**
  per-generator records. Existing prediction references include 122 validation,
  75 test, and 3 train tables.
- All **692** source artifacts listed in the manifest were rechecked by size
  and SHA-256; all seven companion-deliverable hashes and sizes match. Run,
  metric, history, prediction-path and checkpoint-hash joins passed.

### Limitations

- The 44 historical runs flagged for a feature-column-order mismatch are
  retained but unreliable for performance comparison. The incomplete RGB run
  remains 9/20 epochs with metadata status `running`. Phase 8 train metrics and
  predictions exist only for three exact checkpoint-hash matches. No AE,
  hybrid-AE, or fusion full-scale training run was found in the inventoried
  roots.
- Predictions are referenced rather than duplicated; missing per-epoch
  classification metrics, training loss for tree models, and unavailable split
  metrics remain missing rather than inferred.

---

## 2026-12-07 — Active RGB Matrix Finalized to RGB / RGB+PiD (Lab Removed from Active Paths)

### Changed

- `src/experiments/registry.py`: RGB matrix replaced with exactly 11 distinct `rgb_v2_*`
  configurations — RGB-only and RGB+PiD MobileNetV3-Small baselines (256px/100%),
  three RGB+PiD backbone variants (MobileNetV3-Large, ShuffleNetV2-Small/Large),
  three RGB+PiD resolution variants (128/192/224px), three RGB+PiD training-fraction
  variants (10/25/50%). Shared baselines are not duplicated. The five AE/hybrid
  registrations are unchanged. No Lab or RGB+Lab entry remains active.
- `src/rgb/input_contract.py` (new): active input contract (`rgb` = 3ch R,G,B;
  `rgb_pid` = 6ch R,G,B,PiD_R,PiD_G,PiD_B); Lab-dependent legacy modes rejected.
- `src/rgb/split_dataset.py`, `src/rgb/dataset.py`: active datasets expose only
  RGB / RGB+PiD; canonical RGB is resized to the target resolution **before** PiD
  extraction. PiD remains the approved DEC-015 implementation, unchanged.
- `src/training/models.py`: first-convolution expansion preserves pretrained RGB
  weights in the original channels and zero-initializes added PiD channels for
  every backbone (MobileNetV3-Small/Large, ShuffleNetV2-Small/Large each inspected
  individually).
- `src/rgb/pid_cache.py` (new): optional lossless Zarr v2 PiD cache for full
  deduplicated train/validation splits only (test forbidden), with stable-ID/label
  checks, manifest checksum + dataset/preprocessing/PiD metadata, per-map SHA-256,
  bounded-memory chunked writes, atomic publication, stale/incomplete/corrupt
  rejection, on-the-fly fallback when absent, and a storage gate (estimate +
  temporary overhead + 5 GiB reserve). CLI: `preflight`, `build`, `benchmark`.
  No full cache was built.
- Historical Lab implementation files, historical tests, and all historical
  checkpoints/outputs (including completed Mode A and the partial Mode B checkpoint)
  are preserved untouched.

### Verification (RESULT)

- `src/rgb/tests/test_pid_cache.py`: 9/9 PASS (channel counts/order/shapes,
  resize-before-PiD, PiD parity, stem weight transfer + zero PiD init, initial
  output parity for all four backbones, 11-config registry without Lab, cache
  round-trip with ID/label/manifest checks, stale/incomplete/corrupt rejection,
  test-split build prohibition). No project images or test data accessed.
- `tests/test_registry_redesign.py`: 12/12 PASS (one assertion updated to pin the
  new requested 11-config RGB matrix instead of the old 13-config matrix).
- `src/ae/tests/`: 28/28 PASS (AE pipeline unchanged).
- `tests/test_experiment_framework.py` (non-test-split subset): 8/8 PASS;
  `tests/test_test_runners.py` (import/preflight/error subset): 3/3 PASS.
- Preflight CLI demonstrated: small probe passes with reserve accounted; the full
  256px train cache is stopped by the storage gate (42.1 GB required vs ~8.2 GB
  free) with no cache created.
- Test-split-accessing suites were deliberately **not run** this phase.

### Not changed / deviations

- Historical `src/rgb/tests/test_branch_a_lab.py`, `test_branch_b_nqp.py`,
  `test_dataset.py` exercise intentionally inactive Lab/mode paths and are
  preserved verbatim but excluded from the active test run.
- No RGB or AE training started; no test split accessed; sample IDs and official
  splits untouched.

---

## 2026-12-07 — Lightweight Integration Verification & Documentation Finalization

### Verified (RESULT — static inspection, imports, registry checks, synthetic smoke only)

- Registry resolution: exactly 11 distinct `rgb_v2_*` RGB configurations
  (groups: 2 baselines, 3 backbones, 3 resolutions, 3 fractions) and 5 unchanged
  AE/hybrid configurations, resolved through `build_default_registry()`.
- Channel contracts: RGB-only = 3ch (R,G,B), RGB+PiD = 6ch
  (R,G,B,PiD_R,PiD_G,PiD_B); one RGB batch and one RGB+PiD batch passed through
  the actual registry-configured models and a real optimizer training step
  (MobileNetV3-Small smoke; MobileNetV3-Large and both ShuffleNetV2 variants
  verified by 6-channel forward).
- Runner resolution: `validate_rgb_experiment_config` accepts all 11 new IDs with
  the correct input kind/channels; `run_rgb_experiment` requires the deduplicated
  manifest (`MINOR_DEDUP_MANIFEST_DIR`), sets dataset version
  `defactify_v1_deduplicated_split_v1`, and resolves the input contract, cache
  lookup and model factory correctly.
- PiD cache guards: test-split build/read rejected; storage gate stops the full
  256px train cache (42.05 GB required vs ~8.15 GB free including 5 GiB reserve
  and temporary overhead) without creating any cache.
- Output-path isolation: no `rgb_v2_*` output directories exist; historical
  outputs (`rgb_mobilenet_v3_small_mode_A_r256_f100`, audit roots) cannot collide
  with the new IDs.
- Active test suites re-run: `src/rgb/tests/test_pid_cache.py` 9/9 PASS;
  `tests/test_registry_redesign.py` 12/12 PASS. No test-split access; no
  full-dataset operations.

### Documentation finalized

- All current architecture/pipeline/training/protocol documentation updated to
  describe RGB/RGB+PiD (3ch/6ch), resize-before-PiD, the exact 11-config matrix
  with comparison purposes, the 5 unchanged AE/hybrid configs, the optional
  PiD-only cache design and storage gate, and the Lab-removal rationale
  (impractical cache storage on available hardware/storage). DEC-017 now records
  the rationale, supersedes DEC-016's matrix scope (MobileNetV3-Large re-included
  as an RGB+PiD backbone variant), and the operating constraints (historical
  artifacts preserved / Mode B not resumed / new IDs / test untouched / training
  not started). Historical entries in CHANGELOG/DECISIONS and historical docs
  (`README_old.md`, `analysis/branch_b_screening/`, `docs/rgb_branch_B.md`) are
  preserved as history.

### Status

- Implementation and lightweight verification complete. Training for the
  redesigned matrix has not started and awaits a separate training-launch review.

---

## 2026-12-07 — RGB v2 Training Matrix Executed (11/11 Validation Runs Complete)

### Run (RESULT)

- All 11 registered `rgb_v2_*` RGB experiments trained sequentially, from scratch,
  on the verified deduplicated train (41,969) / validation (8,991; three-way
  3,596/2,697/2,698) manifests (`MINOR_DEDUP_MANIFEST_DIR`), RGB-only 3ch and
  RGB+PiD 6ch input contracts, on-the-fly PiD after target-resolution resize (no
  disk cache; the full cache still fails the storage gate and was not built).
  Runner summary: `outputs/experiments/rgb_run_summary.json`
  (`{'completed': 11, 'skipped': 0, 'failed': 0, 'interrupted': 0}`).
- Per-experiment best validation metrics (thresholds frozen on `threshold_sel`
  only; test split untouched):
  - `rgb_v2_mobilenet_v3_small_rgb_r256_f100`: ROC-AUC 0.9168 (14 epochs)
  - `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100`: ROC-AUC 0.9973 (18 epochs)
  - `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100`: ROC-AUC 0.9995 (19 epochs)
  - `rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100`: ROC-AUC 0.9973 (20 epochs)
  - `rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100`: ROC-AUC 0.9984 (13 epochs)
  - `rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100`: ROC-AUC 0.9918 (16 epochs)
  - `rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100`: ROC-AUC 0.9965 (13 epochs)
  - `rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100`: ROC-AUC 0.9980 (18 epochs)
  - `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10`: ROC-AUC 0.5502 (9 epochs)
  - `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25`: ROC-AUC 0.9863 (18 epochs)
  - `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50`: ROC-AUC 0.9971 (17 epochs)
- Sum of per-experiment run durations 23,828.6 s (~6.62 h) plus one interrupted
  attempt; wall clock 15:31–22:38 (~7.1 h). Mean epoch 105 s (RGB-only) and
  172 s (RGB+PiD 256px, ~1.5 ms/sample PiD overhead, consistent with DEC-015).
  GPU util averaged 13–37% and peak allocated VRAM ≤ 562 MB of 3,787 MB: the
  serial CPU input pipeline (decode + on-the-fly PiD) remains the dominant
  bottleneck, not the GPU. Per-epoch metrics/resources recorded in every
  `training_history.json`.

### PROBLEM → FIX (verified)

- **PROBLEM (resume):** `PyTorchTrainer.load_checkpoint` restored RNG state
  loaded via `torch.load(map_location=self.device)`; on CUDA the RNG ByteTensor
  lands on the GPU and `torch.set_rng_state` raises
  `TypeError: RNG state must be a torch.ByteTensor`, so interrupted-run resumption
  failed on GPU. **FIX:** `src/training/trainer.py` restores CPU copies of the
  torch/cuda RNG states. Verified by a kill-and-resume smoke (continued at the
  checkpointed epoch with preserved counters) and
  `tests/test_experiment_framework.py::test_08_and_09_checkpoint_save_load_resumption_and_compatibility` (PASS).
- **PROBLEM (memory, first launch):** with the runner default `num_workers=2`,
  the DataLoader worker tree retained ~9.7 GB over one epoch (measured ~4.8 GB
  per worker vs the ~170 MB/worker design estimate in `src/data/parquet_rows.py`;
  ~98 MB row-group column buffers retained across cache eviction). The approved
  RAM guard correctly aborted the first experiment at epoch 2
  (`ResourceLimitError`, 1.52 GB available < 3.81 GB threshold); no guard was
  weakened. **Mitigation (not a pipeline/methodology change):** the run was
  re-executed with the runner's documented safe option `num_workers=0`
  ("0 or 2 recommended"), resuming experiment 1 from its own checkpoint; RAM
  stabilized (~6.3 GB peak RSS, ~5.3 GB available) and all 11 experiments
  completed with guards fully armed. The worker memory amplification is tracked
  as pending work in PROJECT.md §19.
- `src/training/resource_safety.py::MemoryGuard.snapshot` extended additively to
  also record CPU%, swap and disk usage per epoch (requirement: per-epoch
  resource records; no behavioral change to any check).

### Not changed / deviations

- No methodology change: hyperparameters, seeds, split membership, validation
  protocol (three-way with `threshold_sel`-only frozen thresholds), model
  settings and the approved PiD implementation are unchanged. Effective batch
  size 16 vs registered 32 is the runner's own documented 4 GB-VRAM safeguard
  (recorded as requested=32/actual=16 in every run), unchanged from the
  historical Mode A execution. Execution used `num_workers=0` as described above.
- Experiment 1 (`rgb_v2_mobilenet_v3_small_rgb_r256_f100`) has a mixed execution
  record: epoch 0 ran under the aborted 2-worker attempt (guarded stop), epochs
  1–13 under the resumed `num_workers=0` run; sample order/contents are sampler-
  and checkpoint-RNG-deterministic across the resume.
- Historical artifacts (Mode A outputs, partial Mode B checkpoint, audit roots,
  raw Parquet, official splits, deduplicated manifests, phase 7/8/9/10 outputs)
  verified untouched (mtime comparison over the full run window). No test-split
  file or artifact was read or written during training or model selection.

---

## 2026-12-08 — RGB v2 Final Evaluation: Train + Test Predictions & Metrics (11/11)

### Run (RESULT)

- Evaluation-only phase (`outputs/rgb_v2_final_evaluation_v1/`). All 11 `rgb_v2_*`
  checkpoints (`best_checkpoint.pt`, compatibility-verified) evaluated sequentially
  with `torch.inference_mode()`, `num_workers=0`, full resource guards, incremental
  writes and resumable progress. Populations: deduplicated train 41,969 and
  deduplicated test 44,988 (count taken from the manifest). Frozen `threshold_sel`
  thresholds (2,698 samples, `balanced_accuracy` criterion) reused verbatim from
  each experiment's training-time `validation_results.json`; validation results
  preserved read-only. `rgb_run` artifacts untouched.
- Metric definitions are the forensic ones (`src.evaluation.metrics`), including
  the phase7 per-generator definitions imported verbatim from the historical
  `phase7_evaluate.py`. `pr_auc` is Average Precision (forensic definition);
  trapezoidal PR-AUC is stored separately and labelled `pr_auc_trapezoidal`.
  Supplementary (not in forensic impl): Brier score, 10-bin calibration/ECE,
  score histograms, ROC/PR curve CSVs, TPR@10%FPR, and group-aware bootstrap
  CIs (caption-family resampling, 200 reps, seed 42).
- Test results (frozen thresholds): best model
  `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` (ROC-AUC 0.9995, AP 0.9999,
  balanced accuracy 0.9916, F1 0.9925); RGB-only baseline 0.8416/0.7781/0.7993.
  Monotonic resolution trend (128→256px: 0.9827→0.9975); fraction trend
  (10/25/50/100%: 0.5322/0.9792/0.9939/0.9975); architecture: MobileNetV3-Large
  > ShuffleNetV2-Large ≈ MobileNetV3-Small > ShuffleNetV2-Small (test ROC-AUC).
  Efficiency: 0.28–0.94 ms/img GPU model-only; end-to-end 158–610 img/s limited
  by on-the-fly CPU preprocessing (consistent with the training-phase finding).

### Integrity (FACT + limitation)

- All §7 checks pass: manifest checksums verified; 0 train/test `image_id`
  overlap; 0 label mismatches vs raw Parquet (86,957 rows checked); every sample
  predicted exactly once per model; prediction/label alignment re-verified from
  stored Parquet (independent metric recomputation matches stored metrics to
  1e-12); no test information entered training, thresholds or model selection.
- **Limitation (documented, not concealed):** exact-hash overlap between retained
  train and test is 0, but 31 caption/source-image families span both manifests
  (240 train rows, 930 test rows ≈ 2.07% of test). Test numbers do not prove
  source-family-independent generalization; tracked as pending work
  (PROJECT.md §19). No unseen-generator generalization is claimed.

### Deviations / notes

- New runner scripts live with their output following the phase7/phase8
  convention (`rgb_v2_evaluate.py`, `rgb_v2_finalize.py`).
- `src/evaluation/evaluator.py` RGB prediction path now uses
  `torch.inference_mode()` (performance only; forensic path unchanged).
- One cosmetic fix: per-experiment report "Files" line formatting (reports
  regenerated from stored metrics; no metrics changed).
- Historical forensic/RGB training artifacts, manifests, raw Parquet and frozen
  thresholds verified untouched (mtime scan of protected trees).

---

## 2026-12-08 — RGB v2 Phase 1 Results Audit & Phase 2 Leakage/Shortcut Investigation (COMPLETE); Generalization Roadmap Adopted (DEC-018)

### Phase 1 — Independent results audit (`outputs/rgb_v2_final_evaluation_v1/audit/`)

- FACT: all 693 stored metric values (11 models × TRAIN/VALIDATION/TEST) were
  independently recomputed from the saved prediction Parquets with formulas
  separate from the project's metric module. Max absolute discrepancy 2.2e-16;
  all confusion matrices exactly equal; positive class = `label_a` 1 (AI)
  verified by label↔generator mapping and score orientation; threshold
  application exactly `score >= frozen_threshold`; Average Precision and
  trapezoidal PR-AUC correctly distinguished; train/test prediction files
  distinct (no reuse). Full report:
  `audit/phase1_complete_results.md`; machine-readable:
  `audit/phase1_all_metrics.csv`, `audit/phase1_recompute_checks.json`.
- FACT: notable results retained in the tables include the RGB-only model's
  train−test gap (ROC-AUC −0.111) and the near-chance f10 model; no metric was
  omitted for poor performance.

### Phase 2 — Leakage, shortcut and implementation investigation
(`outputs/rgb_v2_final_evaluation_v1/audit/phase2/phase2_leakage_investigation.md`)

- FACT (model inputs): models receive only RGB pixels and pixel-derived PiD;
  labels are targets only; `compute_pid_residual`'s `sample_id` is unused in the
  computation; `src/data/pixel_input_contract.py` enforces the pixel-only
  contract. **No metadata input leakage confirmed.**
- FACT (families): every 6-row source family (1 real + 5 generated variants)
  is whole within one official split (0 nonconforming groups of 9,943);
  project splits ≡ official Defactify splits. **No true source-family crossing
  confirmed.** The previously flagged "31 shared families" are caption
  collisions between unrelated families (55 caption strings span splits,
  240 train / 930 test rows); cross-split same-caption images showed 0
  near-duplicate pairs under a dHash check (weak detector; residual caution
  retained). This resolves pending item 6 in PROJECT.md §19.
- FACT (shortcut): **original image dimensions alone classify real vs AI with
  100% test accuracy** (AI images square at generator-specific native
  resolutions 270²–1024²; real photos non-square ≤640px). Class-correlated
  resampling/crop artifacts persist after canonical preprocessing (pixel-stat
  classifier AUC 0.76). PROBLEM (classification: strong evidence of dataset
  shortcut availability).
- FACT (PiD): zero-PiD and PiD-permutation ablations reduce performance to
  approximately chance (full-test zero-PiD ROC-AUC 0.575 vs 0.9975;
  permuted-PiD 0.500; noise-PiD 0.564); a small-budget PiD-only diagnostic
  reaches 0.763; PiD_R residual channel dominant. The models genuinely use
  sample-specific PiD content (what that content encodes — forensic traces vs
  the resampling shortcut — is unresolved).
- FACT (robustness): PiD models are insensitive to JPEG recompression q95–q50
  but Gaussian noise σ=5/255 degrades them catastrophically (0.9997 → 0.582)
  while leaving the RGB-only baseline unchanged (0.854 → 0.851).
- INTERPRETATION (not a result): the 0.9995 test ROC-AUC is valid for the
  existing Defactify test distribution but does not establish generalization.

### Changed

- `docs/GENERALIZATION_ROADMAP.md` (NEW): prioritized generalization plan
  (G1 shortcut-controlled evaluation, G2 source-family-disjoint, G3
  leave-one-generator-out, G4 cross-dataset, G5 processing-robust training,
  G6 representations, G7 robustness), each with objective/hypothesis/data/
  protocol/metrics/risks/dependencies; completed precursors distinguished from
  proposed work; `outputs/generalization_v1/` result-storage convention;
  research references with relevance notes.
- `DECISIONS.md`: **DEC-018** — generalization and shortcut-controlled
  evaluation take priority over further architecture development; no model may
  be called "generalizing" without shortcut-controlled, unseen-generator and
  cross-dataset evaluation.
- `PROJECT.md`: status/findings/limitations updated (Phase 1/2 complete,
  shortcut confirmed, §8 known-issues refined, pending-work item 6 resolved,
  roadmap added as the next milestone).
- `README.md`: status block updated with the audit outcome and a roadmap link.
- `docs/RGB_PIPELINE.md`: explicit metadata policy (bookkeeping/diagnostics
  only, never predictive model input).
- `MODULE_MAP.md`: unchanged (no architecture or module-responsibility change).

### Preserved

- All historical artifacts untouched: `outputs/experiments/rgb_v2_*`,
  `outputs/rgb_v2_final_evaluation_v1/` (predictions, metrics, per-experiment
  reports), its `audit/` phase 1/2 reports, forensic phase 7–10 outputs,
  manifests and raw data. No source code, checkpoints, thresholds or PiD
  implementation modified in this change.
