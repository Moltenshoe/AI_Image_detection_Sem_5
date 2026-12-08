# Generalization Roadmap

**Status:** PROPOSED PLAN — approved direction, not yet executed (2026-12-08)
**Owner decision:** DEC-018 (generalization and shortcut-controlled evaluation take priority over further architecture development)
**Related evidence:**
- RGB v2 final evaluation: [`outputs/rgb_v2_final_evaluation_v1/`](../outputs/rgb_v2_final_evaluation_v1/overall_report.md)
- Phase 1 independent results audit: [`outputs/rgb_v2_final_evaluation_v1/audit/phase1_complete_results.md`](../outputs/rgb_v2_final_evaluation_v1/audit/phase1_complete_results.md)
- Phase 2 leakage/shortcut investigation: [`outputs/rgb_v2_final_evaluation_v1/audit/phase2/phase2_leakage_investigation.md`](../outputs/rgb_v2_final_evaluation_v1/audit/phase2/phase2_leakage_investigation.md)

This document is the single location for planned generalization work. Other
documents link here; they do not duplicate its contents.

---

## 1. Why this roadmap exists (established evidence)

**FACT (measured):**
- All 11 `rgb_v2_*` experiments completed; best test ROC-AUC 0.9995 / AP 0.9999
  on the deduplicated Defactify test set (44,988 samples).
- Phase 1 independently recomputed every stored metric from the saved
  predictions with zero discrepancies (max abs diff ≤ 2.2e-16); confusion
  matrices exactly equal; no threshold/label/prediction misuse.
- No metadata enters any model input (Phase 2 code audit, file:line verified).
- No true source family crosses train/validation/test (Phase 2 structural proof:
  every 6-row source family is whole within one official split).
- Original image dimensions alone classify real vs AI with **100% test accuracy**
  (every AI image is square at generator-specific native resolutions — DALL-E3
  270², Midjourney 436², SD2.1 768², SDXL/SD3 1024²; every real photo is
  non-square ≤ 640px).
- Class-correlated resampling/crop artifacts remain visible in pixel statistics
  after canonical preprocessing (hand-crafted feature classifier AUC 0.76).
- PiD contributes most of the RGB+PiD models' predictive performance:
  zero-PiD and PiD-permutation ablations reduce performance to approximately
  chance (full-test zero-PiD ROC-AUC 0.575 vs 0.9975; permuted-PiD 0.500).
- Gaussian noise σ=5/255 substantially degrades PiD model performance
  (0.9997 → 0.582) while leaving the RGB-only baseline unchanged
  (0.854 → 0.851).

**INTERPRETATION (not proven):** the PiD models likely lean on fine
quantization/resampling residual statistics that also carry the dataset's
geometry shortcut; how much of the 0.9995 is genuine generator-forensic
learning is **unresolved** and is exactly what this roadmap must measure.

**Working conclusion:** the 0.9995 ROC-AUC is valid for the existing Defactify
test distribution but does not establish generalization. The next objective is
a detector that generalizes beyond Defactify and does not depend on
dataset-specific processing artifacts.

---

## 2. Roadmap (priority order)

Experiments are numbered `G1`–`G7` in priority order, `G<x>.<y>` below them.
**Status markers:** `[DONE]` = executed (with location), `[PROPOSED]` = planned,
not executed. Nothing marked `[PROPOSED]` may be reported as a result.

### G1 — Shortcut-controlled evaluation `[PROPOSED]` (highest priority)

**Objective:** determine how much of the measured RGB v2 performance depends on
the dataset-specific geometry/resampling shortcut rather than forensic content.

**Hypotheses:** (H1) performance drops substantially when real and AI images are
matched for dimensions/aspect ratio and pass through identical resampling and
compression chains; (H2) alternatively, if the drop is small, the models learned
cue content that survives shortcut removal.

| Experiment | Objective | Data | Protocol | Metrics | Risks | Dependencies |
|---|---|---|---|---|---|---|
| **G1.1 Geometry-matched evaluation** | Remove the perfect dims/aspect cue | Existing deduplicated test set; derived view only (no new raw data) | Evaluate frozen checkpoints (no retraining, no threshold changes) on a derived test view where every image is square-cropped at native size before the canonical pipeline, and both classes pass through an identical intermediate resample to a common size; PiD recomputed after transformation with the approved implementation | ROC-AUC, AP, F1, balanced accuracy at the frozen thresholds; drop vs the original test numbers; per-generator metrics | Transforming inputs is itself a distribution change; results must be reported as sensitivity analysis, not as "the" test score; storage cost of derived views (keep derived, do not duplicate the dataset) | Phase 2 findings; frozen `rgb_v2_*` checkpoints; DEC-008 preprocessing code untouched (transformation applied before it) |
| **G1.2 Resampling-chain standardization** | Equalize interpolation/resize histories | Same derived test view as G1.1 | Re-render both classes through one fixed resize/interpolation path (e.g. Lanczos to a fixed intermediate, then the canonical pipeline); compare G1.1/G1.2 against baseline | As G1.1, plus pixel-stat class-separation AUC of the derived view (target: ≈0.5) | Over-normalization can destroy genuine forensic signal too (asymmetric risk; report both directions) | G1.1 harness |
| **G1.3 Shortcut-signature measurement** | Quantify remaining shortcut signal in each view | Derived views from G1.1/G1.2 | Re-run the Phase 2 metadata/pixel-statistic diagnostic classifiers on each derived view | Metadata classifier AUC (expect 1.0 → 0.5 for the neutralized views), pixel-stat AUC | Diagnostic classifiers are proxies for what a CNN can exploit, not exact equivalents | Phase 2 scripts (`audit/phase2/`) reused read-only |

### G2 — Source-family-disjoint evaluation `[PROPOSED]`

**Objective:** guarantee that no real source image and its generated variants can
appear in different splits, and remove residual caption-level overlap.

**Background (FACT):** Phase 2 proved true families never cross splits in the
current Defactify layout; the residual overlap is 55 caption strings reused by
unrelated families (240 train / 930 test rows). A family-disjoint split is
therefore a *hardening* step and a prerequisite for cross-dataset work, not a
leak fix.

| Experiment | Objective | Data | Protocol | Metrics | Risks | Dependencies |
|---|---|---|---|---|---|---|
| **G2.1 Family registry & split construction** | Build verifiable family IDs for all 96,000 rows | Raw Defactify metadata (read-only) | Family key = (caption, official split) — verified exact; build a family registry artifact and a family-disjoint 70/15/15 split proposal (families kept whole; 1:5 class ratio preserved exactly per family) | Split statistics: family counts, class/generator balance, cross-split overlap = 0 | Caption collisions merge unrelated families (9,884 caption strings for 16,000 true families) — grouping is conservative (over-merges), acceptable for splitting | `audit/phase2/family_audit_table.csv` |
| **G2.2 Family-disjoint re-evaluation** | Measure performance under hard family isolation | New family-disjoint manifests (derived; existing manifests untouched) | Train new `gen_v1_*` models on the family-disjoint split with unchanged hyperparameters; evaluate on the disjoint test side; compare to `rgb_v2_*` | Standard metric suite + delta vs rgb_v2 | Training cost on this host (sequential, RAM guards); results not directly comparable to rgb_v2 (different split) — report both | G2.1; DEC-018 storage conventions (§3) |

### G3 — Leave-one-generator-out evaluation `[PROPOSED]`

**Objective:** measure unseen-generator generalization.

| Experiment | Objective | Data | Protocol | Metrics | Risks | Dependencies |
|---|---|---|---|---|---|---|
| **G3.1–G3.5 LOGO runs** | Train without one generator, test on it | Deduplicated manifests (or G2 family-disjoint manifests) | Five runs: hold out SD2.1 / SDXL / SD3 / DALL-E3 / Midjourney in turn from training; evaluate on the held-out generator's rows vs real rows; thresholds selected on `threshold_sel` excluding the held-out generator; final evaluation data isolated from model selection | Per-held-out-generator ROC-AUC, AP, F1, TPR@FPR; real-side FPR | Each generator has a distinct native resolution (270²–1024²), so LOGO results mix "unseen generator" with "unseen resampling distance" — report G1-style shortcut-controlled LOGO as a follow-up (G3.6 `[PROPOSED]`); compute cost ≈ 5 training runs | G1 (to interpret results correctly); DEC-018 storage conventions |
| **G3.6 LOGO under shortcut control** | Separate unseen-generator from unseen-geometry effects | G1 derived views | Repeat G3.1–G3.5 evaluation on G1 views | As G3.1 | Interpretation complexity | G1, G3.1–G3.5 |

### G4 — Cross-dataset evaluation `[PROPOSED]`

**Objective:** test on independent datasets whose generators, sources,
resolutions and processing histories differ from Defactify.

| Experiment | Objective | Data | Protocol | Metrics | Risks | Dependencies |
|---|---|---|---|---|---|---|
| **G4.1 External dataset selection** | Identify 1–2 independent real/AI datasets with licenses and provenance documentation | External datasets (e.g. Synthbuster-style natural images + multiple generators; GenImage-style large corpora — candidates to be validated before use) | Selection report: generator coverage, real-image source, native resolutions, compression history, known confounds; store raw data under a separate, immutable external-data root | Dataset audit statistics (dims/aspect distributions — do these separate classes there too?) | External data provenance/quality unknown until audited; storage limits on this host (~23 GB free) | DEC-002-style immutability policy for external raw data |
| **G4.2 Zero-shot cross-dataset evaluation** | Measure out-of-distribution generalization | G4.1 datasets | Evaluate frozen Defactify-trained checkpoints without retraining or tuning on external test sets; thresholds transported frozen AND reported at a fixed 0.5 | Full metric suite per dataset; per-generator where available | Dataset shift may be dominated by pipeline differences (which is itself a finding, to be documented like Phase 2) | G4.1; G1 (interpreting shift) |
| **G4.3 Cross-dataset discrepancy documentation** | Explain the shift | G4.1/G4.2 | Document generator, source, resolution and processing-history differences and correlate them with score shifts | Score distribution statistics per dataset | Correlation ≠ causation | G4.2 |

### G5 — Processing-robust training `[PROPOSED]`

**Objective:** reduce dependence on processing artifacts by training with
symmetric processing augmentation.

**Hypothesis:** processing augmentation degrades the in-distribution score
slightly but substantially improves G1/G3/G4 robustness and noise stability.

| Experiment | Objective | Data | Protocol | Metrics | Risks | Dependencies |
|---|---|---|---|---|---|---|
| **G5.1 Augmentation design & verification** | Define a symmetric transform suite | Training manifest rows | Transforms applied to the original decoded image before canonical preprocessing, identically for both classes: resize/interpolation variation, JPEG recompression (q grid), downscale/upscale, mild blur/noise/color/brightness, random crops and aspect-ratio variation; **PiD recomputed after each transformed image** with the approved implementation (DEC-015 unchanged) | Augmentation coverage report; per-transform class-balance checks (transforms must not correlate with labels) | Augmentations that differ per class reintroduce the shortcut — enforce symmetry in code review + diagnostic classifier (target AUC ≈ 0.5 on augmented batch metadata) | Phase 2 robustness findings (noise fragility, JPEG immunity) |
| **G5.2 Augmented training runs** | Train shortcut-resistant models | Training/validation manifests (unchanged splits) | Train `gen_v1_rgb_aug` / `gen_v1_rgb_pid_aug` with G5.1 suite; same architecture/hyperparameters as the paired rgb_v2 baselines for comparability | Validation metrics + full G7 robustness suite + G1/G3/G4 evaluations | Augmentation may suppress genuine forensic cues (report trade-off); long training runs on this host | G5.1; G1 harness |
| **G5.3 Ablation of augmentation families** | Attribute robustness gains | As G5.2 | One run per augmentation family (compression-only, resampling-only, noise-only, geometry-only) | Metric deltas per family | Compute cost (4+ runs) | G5.2 |

### G6 — Representation experiments `[PROPOSED]`

**Objective:** decompose what each representation contributes under shortcut
control, and test stronger representations.

**Completed precursors (FACT):** Phase 2 finished the diagnostic versions of
(1) RGB-only vs RGB+PiD comparison (test AUC 0.8416 vs 0.9975), (2) PiD-only
diagnostic classifier (2-epoch diagnostic budget, AUC 0.763), (3) zero-PiD /
channel / permutation / noise ablations. Those are diagnostics, not the
full-budget experiments below.

| Experiment | Objective | Protocol | Metrics | Risks | Dependencies |
|---|---|---|---|---|---|
| **G6.1 Full-budget PiD-only** | Establish what PiD alone achieves | Train PiD-only (3ch) with the standard 15-epoch schedule | Standard suite under G1 views | May confirm shortcut-heavy PiD or genuine signal | G1 views for interpretation |
| **G6.2 RGB-only vs RGB+PiD vs PiD-only (matched budget)** | Clean representation comparison | Same budget/schedule across representations | Standard suite + G7 robustness | — | G6.1 |
| **G6.3 RGB+PiD + G5 augmentation** | Best-of combination | G5.2 run evaluated under G1/G3/G4 | Full suite | — | G5.2 |
| **G6.4 Pretrained lightweight backbones** | Test whether pretrained semantics reduce shortcut reliance | Same protocol with available pretrained lightweight backbones | Full suite + calibration | Pretrained weights introduce external data provenance questions (document) | G1 |
| **G6.5 Patch-based detection & aggregation** | Test localization-based evidence | Patch crops with score aggregation (mean/max/attention) | Full suite + patch-size sensitivity | More compute; patch statistics may themselves be shortcut carriers | G1 |

### G7 — Robustness evaluation `[PROPOSED]` (completed precursor exists)

**Completed precursor (FACT):** Phase 2 ran a 3-model × 10-transform
inference-only robustness sweep on a 4,500-row test subset
(`audit/phase2/robustness_results.json`): JPEG q95–q50 ≈ no effect on PiD
models; Gaussian noise σ=5/255 catastrophic for PiD models (0.9997→0.582);
blur/downscale hurt RGB-only (−0.14/−0.15).

| Experiment | Objective | Protocol | Metrics | Risks | Dependencies |
|---|---|---|---|---|---|
| **G7.1 Standard robustness grid** | Full-suite robustness for all future `gen_v1_*` models | Compression grid (q95/85/75/50/20), resize/downscale-upscale, noise sweep σ∈{1,2,3,5,8}/255, blur, color/brightness, alternate processing pipelines; identical transforms for both classes; PiD recomputed after transforms | Metric table per transform + degradation curves | Grid size; keep subsets fixed and seeded for comparability | G1 harness; frozen thresholds |
| **G7.2 Pipeline-shift robustness** | Different image-processing pipelines | Re-encode/resample views (e.g. WebP round-trip, different interpolation) | As G7.1 | — | G7.1 |
| **G7.3 Noise-dependence fingerprint** | Track residual-dependence across models | σ-sweep curves for every trained model | AUC(σ) curves | Interpretive only | G7.1 |

---

## 3. Result storage convention (future experiments)

All future generalization work writes under a **new versioned root**:

```text
outputs/generalization_v1/
  <experiment_id>/                      # versioned IDs: gen_v1_<topic>_<variant>_<seed?>
    experiment_config.json              # full configuration (hyperparameters, transforms)
    dataset_identity.json               # dataset + manifest identifiers, checksums
    split_definition.json               # exact split/family/manifest membership + seed
    seeds.json                          # all random seeds used
    checkpoint_refs.json                # checkpoint paths + SHA-256 hashes
    training_history.json               # if training was performed
    validation_metrics.json
    test_predictions/<dataset>.parquet  # per-sample predictions, never overwritten
    confusion_matrices/
    curves/                             # ROC and precision-recall curves
    overall_metrics.json                # standard classification/ranking/operating metrics
    per_generator_metrics.csv
    per_dataset_metrics.csv
    robustness/                         # G7 tables and curves
    resource_usage.json                 # RAM/VRAM/disk/time
    report.md                           # final experiment report
```

Rules:
- Every experiment must be reproducible and traceable to its configuration,
  seeds, and input manifests (record manifest SHA-256; reuse the integrity
  discipline of `outputs/rgb_v2_final_evaluation_v1/`).
- **Never overwrite historical results.** New runs get new versioned
  experiment IDs; original predictions are preserved exactly as produced.
- Evaluation-only work that audits *existing* results continues to live under
  the artifact root it audits (e.g. `outputs/rgb_v2_final_evaluation_v1/audit/`),
  preserving Phase 1 and Phase 2 as completed historical investigations.
- Historical roots (`outputs/experiments/rgb_v2_*`,
  `outputs/rgb_v2_final_evaluation_v1/`, forensic phase7–10 outputs) are
  immutable.

---

## 4. Metadata policy (applies to all future experiments)

Metadata (captions, image IDs, generator names, original dimensions, file
sizes, EXIF/container fields, sample indices, split names, source file/row) is
used for **bookkeeping, auditing, split construction and diagnostics only**.
It must never be a predictive model input. This policy is enforced by
`src/data/pixel_input_contract.py` and was verified end-to-end in the Phase 2
code audit. Diagnostic classifiers that deliberately use metadata (Phase 2
sections 3/5, G1.3) are leakage probes, not detectors.

---

## 5. References and their relevance

1. **NeurIPS 2024 — Breaking Semantic Artifacts for Generalized AI-generated
   Image Detection**
   ([link](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6dddcff5b115b40c998a08fbd1cea4d7-Abstract-Conference.html)).
   *Relevance:* shows detectors can latch onto semantic/dataset artifacts
   instead of generative traces, and that breaking such artifacts is necessary
   for cross-dataset generalization. Directly motivates G1 (shortcut-controlled
   evaluation) and G5 (processing-robust training): our perfect
   dimension/aspect shortcut is a structural artifact of exactly this kind.
2. **ICML 2026 — Where Detectors Fail: Probing Generative Space for
   Generalizable AI-Generated Image Detection**
   ([link](https://proceedings.mlr.press/v306/cao26s.html)).
   *Relevance:* probes *where* in generative space detectors fail, motivating
   coverage-oriented evaluation rather than single-test-set scores. Motivates
   G3 (leave-one-generator-out) and G4 (cross-dataset), and the practice of
   per-generator/per-dataset reporting in our storage convention (§3).
3. **2026 systematic review — Cross-generator generalization and physical
   consistency cues**
   ([link](https://link.springer.com/article/10.1007/s44163-026-02820-w)).
   *Relevance:* surveys cross-generator generalization and identifies physical
   consistency cues as promising generalizable evidence. Motivates G6
   (representation experiments, including patch-based and pretrained
   backbones) and the goal of moving beyond processing-sensitive residual
   statistics (our PiD noise-fragility finding).

Claims from these papers are motivation only; none of their results is claimed
as a result of this project.

---

## 6. Order of execution and gates

```text
G1 (shortcut-controlled evaluation)     <- must complete first; its outcome
                                           determines how G3–G7 are interpreted
G2 (family-disjoint hardening)          <- can run in parallel with G1
G3 (leave-one-generator-out)            <- after G1 (interpretation gate)
G4 (cross-dataset)                      <- after G4.1 audit; G1 recommended first
G5 (processing-robust training)         <- after G1 (augmentation design depends on
                                           which artifacts matter)
G6 (representations)                    <- alongside G5
G7 (robustness)                         <- runs for every produced model
```

Gate rule: no model produced under this roadmap may be described as
"generalizing" until it has been evaluated under G1 (shortcut-controlled), G3
(unseen generator) and G4 (cross-dataset). In-distribution Defactify metrics
alone are not sufficient evidence.
