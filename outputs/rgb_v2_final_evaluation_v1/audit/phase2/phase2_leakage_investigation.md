# RGB v2 — Phase 2: Leakage, Shortcut and Implementation Investigation

**Scope:** read-only investigation of whether the RGB v2 test performance
(best test ROC-AUC 0.9995 / AP 0.9999) reflects genuine visual forensic
learning, data leakage, or dataset-specific shortcuts.

**Compliance:** no existing code, checkpoints, datasets, manifests or results
were modified. The original 11 experiments were not retrained. PiD
implementation and frozen thresholds untouched. Test labels were never used
for training or threshold selection (the one new diagnostic model uses
train-side rows only for thresholding). All runs sequential, single-process,
with the project's resource guards observable (peak observed: ~5 GB RAM used of
15 GB, ~1.5 GB VRAM of 3.8 GB). Everything written under
`outputs/rgb_v2_final_evaluation_v1/audit/phase2/` only.

**Finding classification** (as required):
1. Confirmed implementation or data leakage
2. Strong evidence of dataset shortcut learning
3. Possible shortcut requiring further testing
4. Evidence consistent with genuine forensic learning
5. No issue detected by the specific test

---

## Executive summary

| # | Test | Verdict |
|---|------|---------|
| 1 | Model inputs contain only pixels (+ PiD of pixels) | **5** — no issue detected (verified at code level, incl. unused `sample_id`) |
| 2 | Source-family leakage across splits | **5** for true families (zero crossing — verified structurally); **3** for caption-collision residual (55 caption strings, dHash check clean but weak detector) |
| 3 | Metadata-only shortcuts | **2** — original image dimensions alone classify real vs AI with **100% test accuracy** (square AI vs non-square real; generator-specific native resolutions) |
| 4 | PiD contribution | **4** (models genuinely use sample-specific PiD content: zero/permuted/noise collapse) + **3** (forensic vs resampling-shortcut origin unresolved) |
| 5 | Preprocessing shortcuts | **2** — class-correlated resampling/crop artifacts present after canonical preprocessing (pixel-stat AUC 0.76); metadata geometry perfect (1.0) |
| 6 | Robustness | **5** for JPEG/blur/brightness; **2/3** flag: Gaussian noise σ=5/255 destroys PiD models (0.9997→0.582) while leaving the RGB-only model untouched (0.854→0.851) |

**Bottom line:** there is no implementation leakage and no source-family
leakage. However, the dataset contains a *perfect* class-separating structural
shortcut (native aspect ratio / resolution), the canonical preprocessing
converts it into pixel-visible resampling signatures, and the PiD residual is
maximally sensitive to exactly those signatures (evidence: noise fragility,
JPEG immunity, red-channel residual dominance). The reported metrics are
numerically correct but are **not, by themselves, evidence of generator-forensic
learning**. A shortcut-controlled evaluation is required to separate the two.

---

## 1. Model-input audit (code inspection)

**Question:** do the models receive only RGB pixels and PiD features derived
from those pixels, with metadata never entering the input?

**Evidence chain (file:line references):**

| Stage | Location | What happens |
|---|---|---|
| Image decode + Block 1 | `src/data/preprocessing.py:108-135` (`preprocess`), `src/data/split_dataset.py:377-390` (`_load_canonical_rgb_uint8`) | Parquet `Image["bytes"]` → PIL → RGB → centered square crop (`preprocessing.py:61`) → `cv2.INTER_AREA` resize to 256 (`preprocessing.py:86`) |
| Tensorization | `src/data/split_dataset.py:392-419` (`SplitImageDataset.__getitem__`) | `torch.from_numpy(arr).permute(2,0,1).float()/255`; returns `(tensor, label_a, meta)` — **labels and metadata are separate return values, never concatenated into the tensor** |
| PiD | `src/rgb/split_dataset.py:79-105` (`RGBSplitDataset.__getitem__`) | `pid_map = compute_pid_residual(rgb, s=0.2, sample_id=meta["image_id"])`; model input = `torch.cat([rgb, pid_map], dim=0)` (6 channels) |
| PiD math | `src/rgb/branch_b_nqp/pid.py:99-159` | Deterministic BT.601 YCbCr round-trip quantization residual `Δ = x − x̂`. **`sample_id` is documented "for pipeline interface compatibility" and appears nowhere in the computation body** — the image ID cannot influence PiD content (verified by reading the full function) |
| Model | `src/training/models.py:94-124` (`MobileNetV3Classifier.forward(x)`) | Single tensor argument; no metadata pathway; input channels 3 (rgb) or 6 (rgb_pid) from `MODE_CHANNELS` |
| Training step | `src/training/trainer.py:227-247` | `inputs, labels = _unpack_batch(batch)`; `targets = labels…`; `logits = self.model(inputs)` — labels are **targets only** |
| Evaluation | `src/evaluation/evaluator.py:159-160, 203` | `logits = self.model(xb)`; `sigmoid` → probabilities |
| Contract enforcement | `src/data/pixel_input_contract.py:41-96` | Explicit enforced contract banning non-pixel feature names (`label_a/label_b/label`, `image_id/sample_idx/split/source_path`, `filename|generator|caption`, file-size/EXIF/metadata patterns) via `assert_pixel_only_feature_names` / `assert_pixel_only_matrix`; the file itself documents the distinction "metadata leakage vs dataset shortcut risk" (lines 4-21) |

Also verified in Phase 1 (see `phase1_recompute_checks.json`): label ↔ generator
mapping consistent on all splits; prediction/label alignment exact; positive
class = `label_a`=1 (AI); `score ≥ threshold` application exact.

**Not model inputs (confirmed):** filenames, image IDs, generator names,
captions, original dimensions, file sizes, labels, sample indices, split names.

**Verdict: 5 — no issue detected.** *(Known residual, documented by the
contract itself: crop/resize artifacts visible in pixels are a shortcut risk,
not metadata leakage — see sections 4–5.)*

---

## 2. Source-family leakage (the 31 previously flagged families)

**Dataset structure (established here):** Defactify-2 raw shards contain **16,000
source families of exactly 6 rows**: the real source image (Label_B 0) plus the
five generator variants SD2.1/SDXL/SD3/DALL-E3/Midjourney (Label_B 1-5), all
sharing one `Caption`. Verified: every (caption, official-split) group is
k×6 rows with exact k×{0,…,5} composition — **9,943 groups, 0 nonconforming**
(`family_structure_and_neardup.json`).

**Split construction (established here):** project split ≡ official Defactify-2
split, 1:1 (`family_audit_summary.json` → `shard_vs_project_split`):
train ← `train-*` shards (42,000), validation ← `validation-*` (9,000),
test ← `test-*` (45,000).

**Consequences — answers to the five questions:**

1. **All five generated variants of a source image in the same split?** YES.
   Since each family is whole within one official split and splits map 1:1,
   no family's variants are split. Directly confirmed for the 7,000 families
   in the family-block-ordered train shards
   (`family_audit_summary.json` → `true_family_spanning`: 0 spanning families,
   0 generator-variant inconsistencies) and implied for all others by the
   whole-family-multiples invariant.
2. **Real source image and generated counterparts crossing splits?** NO — same
   argument; 0 `families_real_vs_generated_split_mismatch` in the directly
   verified shards.
3. **Identical captions across splits?** YES — this is what Phase 1 detected.
   **55 caption strings span ≥2 project splits** (31 specifically train∩test,
   exactly reproducing Phase 1's counts of 240 train / 930 test rows =
   2.07% of test; overall 378 train / 192 validation / 1,020 test rows).
   These are **caption collisions**: generic prompt strings reused by *different*
   source families in different splits (e.g. train has 1 family with the
   caption, test has 5 unrelated families with the same caption — see
   `family_spanning_detail.csv`).
4. **Different images from the same source family crossing splits?** NO (points
   1–2). Additional content check: for all 63 cross-split same-caption
   comparisons, 64-bit dHash Hamming distances between decoded originals:
   **minimum 9/64, zero pairs ≤6** (near-duplicate threshold), 5 pairs ≤12
   (weakly similar, expected for generic same-topic captions)
   (`shared_caption_neardup_pairs.csv`).
5. **Family IDs / sample indices / ordering revealing split patterns?** NO.
   `sample_idx` train-vs-test rank AUC = **0.533** (chance);
   `metadata_shortcut_results.csv` set D (ordering) ROC-AUC 0.499–0.502.
   (`source_file`/`source_row` do encode provenance but never enter any model —
   section 1.)

**Row proportions affected (caption-collision rows):** train 0.99% (378),
validation 2.14% (192), test 2.27% (1,020); for train∩test specifically
0.57% / 2.07% (reproduces Phase 1 exactly).

**Refinement of the Phase-1 integrity note:** Phase 1 stated "exact-duplicate
removal does not separate source-image families". That statement is now
*refined*: true source families never cross splits (verified structurally);
what crosses is caption text between unrelated families. The remaining risk
from those 55 caption collisions is content near-duplication, which the dHash
check did not find — but dHash is a weak detector (64-bit gradient hash), so
this is **classification 3 (possible, weak)**, not proof of absence.

**Verdict:** true source-family leakage **5 (none detected, structurally
impossible under the verified invariants)**; caption-collision residual
**3 (possible, requires a stronger near-duplicate check to fully clear)**.

**Group-disjoint feasibility (item 2.7 of the original spec):** family IDs are
fully recoverable (caption + official split = family key; `source_file` +
`source_row//6` exact for train shards). Each family = 1 real + 5 AI, so a
family-level split preserves the 1:5 class ratio and generator composition
*exactly*. Expected counts for a 70/15/15 family split of the 95,948 retained
rows: ~67,164 / 14,392 / 14,392 (`family_audit_summary.json` →
`group_disjoint_feasibility`). Given the finding above, a family-disjoint split
is **not required** to fix family leakage; a caption-collision-disjoint split
(55 strings) would suffice to remove the residual caption overlap.

---

## 3. Metadata-only shortcut test (diagnostic classifiers)

**Method:** features extracted from manifests + encoded-file headers only (no
pixels); logistic regression / depth-3 tree / random forest fit on TRAIN rows
(41,969), evaluated on TEST rows (44,988). Full table:
`metadata_shortcut_results.csv`; class-wise stats: `metadata_feature_stats.csv`.

| Feature set | Classifier | Accuracy | Bal. acc | ROC-AUC | AP | TN/FP/FN/TP |
|---|---|---|---|---|---|---|
| A dims (w/h/aspect/pixels/crop frac) | tree d3 | **1.0000** | **1.0000** | **1.0000** | 1.0000 | 7500/0/0/37488 |
| A dims | forest | **1.0000** | **1.0000** | **1.0000** | 1.0000 | 7500/0/0/37488 |
| A dims | logreg | 0.9933 | 0.9800 | 0.9993 | 0.9997 | 7200/300/0/37488 |
| B file/compression | forest d8 | 0.8168 | 0.6229 | 0.8189 | 0.9588 | — |
| C caption text stats | any | 0.8333 | 0.5000 | 0.5000 | 0.8333 | chance |
| D ordering (sample_idx) | any | 0.8333 | 0.5000 | 0.499–0.502 | 0.8333 | chance |
| E all metadata | forest/tree | **1.0000** | **1.0000** | **1.0000** | 1.0000 | — |
| F generator_name (direct leakage reference) | any | 1.0000 | 1.0000 | 1.0000 | 1.0000 | (label proxy; forbidden as input) |

**The shortcut mechanism (from `metadata_feature_stats.csv` and raw rows):**

- **Every AI image is exactly square** (aspect ratio 1.0000, std 0.0) with
  generator-specific native resolutions: DALL-E3 270², Midjourney 436² (87 rows
  351²/630²), SD2.1 768², SDXL 1024², SD3 1024².
- **Every real image is non-square** (aspect 1.26 ± 0.35; e.g. 640×480, 500×375;
  width ≤ 640).
- `crop_kept_frac = min/max` alone: single-feature ROC-AUC **0.986**;
  tree on dims: 100%.
- JPEG quality indicators are constant (100, standard quant tables) for both
  classes — those carry zero signal (0.500), and caption text none (0.500).

**Legitimate vs direct-leakage separation:** sets A–E contain no label-derived
field (they are legitimate metadata that exists before labeling); set F
(generator identity) **is** the label and is correctly excluded from model
inputs (section 1). None of A–F is ever consumed by the models — this test
measures *dataset* shortcut availability, not model input contamination.

**Verdict: 2 — strong evidence of dataset shortcut availability.** The label is
decodable from dataset structure alone with perfect accuracy; the same
structure (square-native vs photo-native geometry) determines which
resampling/crop chain the canonical preprocessing applies, making the shortcut
pixel-visible (section 5).

---

## 4. PiD investigation

All conditions use **identical RGB pixels**; only the PiD channels change.
Subset: 6,000 test rows (3,000 Real + 600/generator, seed 42); permutation and
noise seeds 42. Full table: `pid_ablation_results.json`.

**Harness validation:** diagnostic-harness "normal" scores match Phase-1 stored
scores to max abs diff **6.3e-5** (GPU batching nondeterminism) — the harness
faithfully reproduces the evaluation pipeline.

### 4A. RGB-only vs RGB+PiD (paired, from stored Phase-1 predictions)

| | RGB-only (mns) | RGB+PiD (mns) | RGB+PiD (mnl, best) |
|---|---|---|---|
| Test ROC-AUC | 0.8416 | 0.9975 | 0.9995 |
| Per-generator ROC-AUC (SD2.1/SDXL/SD3/DE3/MJ) | .818/.848/.782/.893/.868 | .998/.998/.997/.998/.997 | (≈.999 all) |
| Mean score real / AI | 0.353 / 0.74–0.86 | 0.035 / 0.985–0.995 | 0.008 / 0.980–0.997 |
| Score std (real, AI) | 0.377, 0.28–0.37 | 0.166, 0.05–0.10 | 0.072, 0.05–0.12 |

RGB-only scores are broad and per-generator variable (SD3 recall 0.584); PiD
models are near-saturated and uniform across generators.

### 4B. Zero-PiD (PiD channels = 0 at inference)

| Model | condition | ROC-AUC | Bal acc | F1 |
|---|---|---|---|---|
| mns-pid (subset) | normal | 0.9980 | 0.9802 | 0.9802 |
| mns-pid (subset) | **zero-PiD** | **0.5782** | 0.5053 | 0.0420 |
| mnl-pid (subset) | normal | 0.9996 | 0.9907 | 0.9906 |
| mnl-pid (subset) | **zero-PiD** | **0.4953** | 0.5008 | 0.0066 |
| mns-pid (**full test**, n=44,988) | **zero-PiD** | **0.5747** | 0.5053 | 0.0401 (ΔAUC −0.4228, ΔF1 −0.9493 vs normal) |

After PiD training, the RGB channels alone are nearly useless (worse than the
dedicated RGB-only model's 0.84): the networks offloaded essentially all
decision content to the PiD channels.

### 4C. PiD-only diagnostic classifier (new, diagnostic-only)

MobileNetV3-Small fed **only** the 3 PiD channels (raw residuals, r256),
2 epochs AdamW on 6,000 train rows (seed 42), Youden threshold chosen on a
train-side slice (seed 43, no test labels). Test subset (same 6,000 as above):
**ROC-AUC 0.763, AP 0.769** (`pid_only_results.json`).
PiD alone carries substantial class signal even under a tiny training budget.
*Not established:* what a full-budget PiD-only model would reach (that would be
a new experiment).

### 4D. Channel ablation (subset)

| Condition | ROC-AUC | Bal acc | F1 |
|---|---|---|---|
| normal | 0.9980 | 0.9802 | 0.9802 |
| **PiD_R = 0** | 0.9859 | 0.9197 | 0.9153 |
| PiD_G = 0 | 0.9971 | 0.9718 | 0.9715 |
| PiD_B = 0 | 0.9952 | 0.9562 | 0.9550 |
| all PiD = 0 | 0.5782 | 0.5053 | 0.0420 |

The **red-channel residual dominates** (largest single-channel drop); no single
channel is sufficient.

### 4E. PiD-map permutation (seed 42)

PiD map of a different subset sample inserted (RGB unchanged):
**ROC-AUC 0.5004** (chance). The model uses the *corresponding image's* PiD
content, not merely the presence/scale of PiD-like channels.

### 4F. Random-noise PiD control (seed 42, per-channel mean/std matched)

Gaussian noise with the measured per-channel PiD statistics
(mean ≈ [−0.07, −0.02, 0.01], std ≈ [1.55, 0.77, 0.92]):
**ROC-AUC 0.5637** (near chance).

**What 4B–4F establish (classification 4):** the models' performance derives
from *sample-specific* image-derived residual content. Neither PiD presence,
nor its scale, nor noise with the same statistics substitutes for the real
residual of the real image.
**What they do not establish (classification 3):** whether that residual content
encodes generator-forensic traces or the resampling/geometry shortcut of
section 3/5. PiD is a quantization residual — maximally sensitive to
resampling chains — and the robustness profile (section 6) is consistent with
heavy reliance on fine residual statistics.

---

## 5. Preprocessing-shortcut tests

**Method:** 3,000 train + 3,000 test rows per class (seed 42), decoded from raw
shards, canonical Block 1 preprocessing via the project's own `preprocess()`;
pixel-statistic features on the preprocessed 256×256 images; classifiers
train→test (`preprocess_shortcut_results.csv`, `preprocess_feature_stats.csv`).

| Feature set | Classifier | Bal acc | ROC-AUC |
|---|---|---|---|
| P pixel statistics only (15 features) | logreg | 0.669 | 0.753 |
| P pixel statistics only | forest d8 | 0.689 | 0.760 |
| Q metadata dims only | forest d8 | **1.000** | **1.000** |
| R pixel + dims | forest d8 | **1.000** | **1.000** |

**Class-correlated pixel differences after preprocessing (train means):**
JPEG 8×8 blockiness real 0.59 vs AI 0.14 (single-feature AUC 0.40);
Laplacian variance 1900 vs 1451 (AI smoother); high-frequency energy ratio
0.045 vs 0.037; brightness means differ (119 vs 126 R). Individually weak,
collectively AUC 0.76.

**Deterministic pipeline, class-correlated effect:** the preprocessing code has
no class-conditional branch (section 1) — but because AI images are
native-square at generator-specific resolutions while real photos are
non-square ≤640px, the pipeline applies a **different resampling chain to each
class** (crop+1.9–2.5× downscale for photos vs 0.25–0.95× resize for AI). The
resulting artifacts are visible in the tensor and in the PiD residual.

**Verdict: 2 (shortcut present and pixel-visible),** with the caveat that the
coarse feature set (0.76) does not by itself explain the CNN's 0.9975; a CNN
combines many more cues. How much of the CNN's score is shortcut vs forensics
remains **classification 3** pending shortcut-controlled evaluation.

---

## 6. Robustness tests

Subset: 4,500 test rows (2,250 Real + 450/generator, seed 42). Transforms
applied to the original decoded image before canonical preprocessing; **PiD
recomputed after each transform** at r256 (never stale); identical transforms
for real and AI. Frozen thresholds reused untouched. Full table:
`robustness_results.json`.

ROC-AUC (Δ vs baseline):

| Transform | mnl-pid (best) | sns-pid (light) | mns-rgb (RGB-only) |
|---|---|---|---|
| baseline | 0.9997 | 0.9955 | 0.8542 |
| JPEG q95 | 0.9996 (−0.0001) | 0.9957 (+0.0002) | 0.8542 (±0) |
| JPEG q85 | 0.9999 (+0.0002) | 0.9955 (±0) | 0.8535 (−0.0007) |
| JPEG q75 | 0.9998 (+0.0001) | 0.9956 (+0.0001) | 0.8547 (+0.0005) |
| JPEG q50 | 0.9998 (+0.0001) | 0.9990 (+0.0035) | 0.8502 (−0.0040) |
| downscale×0.5 + upscale | 0.9974 (−0.0023) | 0.9856 (−0.0099) | 0.6999 (−0.1543) |
| Gaussian blur r=1 | 0.9990 (−0.0007) | 0.9905 (−0.0050) | 0.7179 (−0.1363) |
| **Gaussian noise σ=5/255** | **0.5816 (−0.4181)** | **0.5943 (−0.4012)** | 0.8513 (−0.0029) |
| brightness 1.1 / contrast 0.95 | 0.9988 (−0.0009) | 0.9898 (−0.0057) | 0.8558 (+0.0016) |
| alt resample (bicubic 0.8×) | 0.9997 (±0) | 0.9934 (−0.0021) | 0.8146 (−.0396) |

**Findings:**

1. **JPEG immunity (even q50) of the PiD models** — including slight
   *improvements* at low quality. JPEG compression of the original is largely
   erased by the subsequent 256px `INTER_AREA` resampling, so the dominant
   residual signature is the resampling chain itself — identical across JPEG
   conditions. **Classification 3** as evidence of resampling-signature
   reliance.
2. **Catastrophic noise fragility of PiD models (0.9997→0.582) while the
   RGB-only model is unaffected (0.854→0.851).** σ=5/255 noise is invisible to
   humans. A detector relying on semantic/generative cues would degrade
   gradually; a detector keying on tiny quantization residuals is destroyed by
   additive noise dominating those residuals. **Classification 2/3** — strong
   evidence that the PiD models' score rests on fine residual statistics (the
   same statistics that carry the resampling shortcut), not on semantics.
3. Blur/downscale hurt the RGB-only model strongly (−0.14/−0.15) but barely
   affect PiD models at this scale — consistent with different cue bands.

---

## 7. Evidence summary by category

### Confirmed implementation or data leakage (classification 1)
**None found.** Model inputs are pixels and pixel-derived PiD only (section 1,
code-level); no source family crosses splits (section 2, structurally proven);
no prediction/label/threshold misuse (Phase 1: zero metric discrepancies,
thresholds from `threshold_sel` only).

### Strong evidence of dataset shortcut learning (classification 2)
1. **Perfect metadata shortcut:** native aspect/resolution separates the classes
   with 100% test accuracy (section 3).
2. **Pixel-visible preprocessing signature:** class-correlated resampling/crop
   artifacts persist after canonical preprocessing (pixel-stat AUC 0.76;
   section 5).
3. **Noise fragility of PiD models** (0.9997→0.582 at σ=5/255, RGB-only intact)
   — dependence on fine residual statistics (section 6).

### Possible shortcut requiring further testing (classification 3)
1. How much of the 0.9975–0.9995 is the geometry/resampling shortcut vs
   generator-forensic traces — needs shortcut-controlled evaluation (below).
2. Caption-collision residual (55 strings; dHash clean but weak detector).
3. PiD-only under a full training budget (0.763 at 2 epochs/6k rows is a lower
   bound only).
4. JPEG-immunity pattern as resampling-signature evidence (consistent but not
   conclusive alone).

### Evidence consistent with genuine forensic learning (classification 4)
1. Per-sample PiD content is genuinely used: permuted-PiD → 0.500, noise-PiD →
   0.564, zero-PiD → 0.575/0.495 (sections 4B/4E/4F).
2. PiD-only diagnostic reaches 0.763 AUC with a trivial budget — residual
   content carries real class signal beyond any single trivial cue.
3. Channel ablation shows a structured internal representation (red-channel
   residual dominant) rather than a single scalar hack.
4. All four held-out objectives (validation, test, all five generators,
   threshold_sel) behave consistently (Phase 1) — no train/test divergence for
   PiD models (gaps ≤ 0.0035).

### No issue detected (classification 5)
Model-input audit; true source-family leakage; caption text and sample-index
non-signal (AUC 0.50); JPEG-quality/EXIF constants; exact-duplicate and
label-integrity checks (Phase 1); harness fidelity (6.3e-5).

---

## 8. Unresolved questions

1. **Shortcut vs forensics decomposition** — the central open question (see
   recommended experiment 1). Everything observed is *consistent with* the
   models exploiting the square-native resampling signature; nothing yet
   *proves* they ignore genuine generation traces.
2. Stronger near-duplicate detection (e.g. pHash/SSIM/feature-matching) on the
   55 caption-collision families than 64-bit dHash.
3. Full-budget PiD-only and RGB-only curves to separate representation from
   budget effects.
4. Per-resize-factor behavior: each generator has a distinct native resolution;
   per-generator metrics (section 4A) may mix forensic difficulty with
   resampling distance (e.g. DALL-E3 270→256 is nearly 1:1).

## 9. Recommended next experiments (not executed)

1. **Shortcut-controlled evaluation (highest priority):** evaluate the frozen
   models on a version of the test set where the geometry cue is neutralized
   (e.g. square-crop all real photos at native size *before* any resize, and
   uniformly resample all images to a common intermediate size so both classes
   face identical resampling chains). Pure evaluation, no retraining; measure
   the ROC-AUC drop. A large drop would confirm shortcut reliance; a small drop
   would be strong evidence for genuine forensic learning.
2. Noise-sweep curve (σ ∈ {1,2,3,5,8}/255) for the best models as a
   residual-dependence fingerprint.
3. Full-budget PiD-only model (same 15-epoch schedule as the paired run).
4. Caption-collision-disjoint test subset (exclude the 55 strings) to quantify
   that residual alone.
5. pHash/SSIM near-duplicate audit of cross-split caption-collision rows.

## 10. Artifact inventory (all under `audit/phase2/`)

| File | Content |
|---|---|
| `phase2_family_audit.py`, `family_audit_summary.json`, `family_audit_table.csv`, `family_spanning_detail.csv` | family structure, split-spanning stats, ordering patterns, group-disjoint feasibility |
| `phase2_family_content_check.py`, `family_structure_and_neardup.json`, `shared_caption_neardup_pairs.csv` | whole-family invariant proof + cross-split dHash near-dup check |
| `phase2_metadata_shortcuts.py`, `metadata_shortcut_results.csv`, `metadata_feature_stats.csv`, `metadata_shortcut_summary.json` | metadata-only diagnostic classifiers |
| `phase2_preprocess_shortcuts.py`, `preprocess_shortcut_results.csv`, `preprocess_feature_stats.csv`, `preprocess_features_{train,test}.csv` | preprocessing pixel-stat diagnostics |
| `phase2_common.py`, `phase2_pid_diagnostics.py`, `pid_ablation_results.json`, `pid_diagnostics_console.log` | PiD zero/channel/permute/noise ablations + full-test zero-PiD + harness validation |
| `phase2_pid_only_train.py`, `pid_only_results.json`, `pid_only_console.log` | PiD-only diagnostic classifier (new, diagnostic-only) |
| `phase2_robustness.py`, `robustness_results.json`, `robustness_console.log` | robustness transforms (3 models × 10 conditions) |

**Seeds:** subset selection 42 (all diagnostics), permutation 42, noise 42,
threshold slice 43, classifier `random_state=42`. Diagnostics use the exact
canonical preprocessing and the approved PiD implementation (imported, never
modified). Sequential single-process execution; `num_workers=0` semantics
(single process, no DataLoader workers).
