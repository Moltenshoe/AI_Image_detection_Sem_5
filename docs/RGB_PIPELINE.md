# RGB Pipeline — Active Inputs and Experiment Matrix

**Scope:** current RGB classification pipeline in `src/rgb/`, consumed by `src/training/runner.py` and the Block 4 evaluator. Historical Lab and NQP modules, old experiment outputs, and prior decision entries are retained for auditability; they are not part of the active RGB dataset or model-input contract. The approved PiD implementation and preprocessing semantics are unchanged.

**Why Lab was removed from the active pipeline (DEC-017):** the Lab local-correlation representation could not be cached persistently within the available hardware and storage — measured lossless cache requirements for Lab maps exceeded the safe disk budget by a wide margin (tens of GiB required vs. a few GiB available after the protected reserve), and per-epoch on-the-fly computation dominated training time. Lab is therefore removed from the active registry, datasets, runners, cache paths and current documentation. Historical Lab source files, tests and results are preserved unchanged. The active pipeline consists of RGB-only and RGB+PiD.

## Metadata policy

Metadata — captions, image IDs, generator names, original dimensions, file
sizes, EXIF/container fields, sample indices, split names, source file/row — is
used for **bookkeeping, auditing, split construction and diagnostics only**. It
is never a predictive model input: `SplitImageDataset` returns labels and a
metadata record as separate values from the image tensor, PiD is a pure pixel
function (its `sample_id` argument is interface-compatibility only and unused
in the computation), and `src/data/pixel_input_contract.py` enforces the
pixel-only feature contract. This was verified end-to-end in the Phase 2 code
audit (`outputs/rgb_v2_final_evaluation_v1/audit/phase2/phase2_leakage_investigation.md` §1).
Diagnostic classifiers that deliberately use metadata are leakage probes, not
detectors.

## Active image inputs

The Block 1 dataset remains the only source of images, labels, official split membership, and stable IDs. Canonical preprocessing remains the DEC-008/DEC-010 largest centered square crop followed by deterministic 256×256 `cv2.INTER_AREA` resizing to RGB uint8. `SplitImageDataset` derives lower configured resolutions from that canonical RGB image.

| Input kind | Shape | Channel order | Contents |
|---|---:|---|---|
| `rgb` | `[3,R,R]` | R, G, B | Canonical RGB only; true three-channel baseline |
| `rgb_pid` | `[6,R,R]` | R, G, B, PiD_R, PiD_G, PiD_B | Resized canonical RGB followed by the approved PiD map |

`R ∈ {128, 192, 224, 256}`. PiD is computed **after** the RGB image has been resized to `R×R`, through `compute_pid_residual` in `src/rgb/branch_b_nqp/pid.py`, with its approved `s=0.2` implementation and input value semantics. It is deterministic, float32, and signed. No Lab-derived values enter active datasets, inputs, transforms, registries, feature caches, or runners. Legacy Lab-dependent mode aliases are rejected.

For six-channel RGB+PiD models, the first convolution keeps its pretrained RGB weights unchanged and initializes the three added PiD-channel weights to zero. Thus the initial response for an RGB image with zero PiD channels matches the three-channel network before learning the PiD weights. RGB-only models remain three-channel models and do not compute PiD.

## Optional PiD cache

Caching is optional; the exact on-the-fly PiD path remains available when no cache is configured. A configured but stale or corrupt cache raises an error rather than silently falling back. The persistent cache supports only complete deduplicated **train** or **validation** splits—never test—and includes stable IDs, labels, active manifest checksum, dataset/preprocessing versions, resolution, PiD parameters, feature hashes, and completion markers.

The cache uses lossless Zarr v2 storage, one bounded multi-image chunk (at most eight maps) at a time, and same-filesystem atomic publication. Interrupted `.building-*` stores are never accepted as completed caches. Existing targets are never overwritten. Dataset identity and labels are checked against the active deduplicated manifest at construction and access; map hashes are checked on access. Set `MINOR_PID_CACHE_DIR` to enable lookup. Expected files are `pid_train_r<R>.zarr` and `pid_validation_r<R>.zarr`.

Preflight (does not read images or build a cache):

```bash
.venv/bin/python -m src.rgb.pid_cache preflight \
  --split train --resolution 256 --sample-count 41969 \
  --output data/pid_cache/pid_train_r256.zarr
```

The storage gate estimates full cache bytes plus temporary-build overhead and requires at least 5 GiB remaining. `build` performs this gate again before dataset access and rechecks remaining space while constructing. Do not build the full cache unless preflight passes and construction is explicitly authorized. To benchmark an existing cache with a bounded sample:

```bash
.venv/bin/python -m src.rgb.pid_cache benchmark \
  --cache data/pid_cache/pid_train_r256.zarr --split train \
  --resolution 256 --max-samples 256
```

The synthetic test `src/rgb/tests/test_pid_cache.py` verifies cache round-trip and rejection paths without accessing project data or test split.

## Exactly 11 registered RGB experiments

The active registry has the following structure, each configuration a distinct ID:

| # | Experiment ID | Group | Comparison purpose |
|---|---|---|---|
| 1 | `rgb_v2_mobilenet_v3_small_rgb_r256_f100` | `rgb_baselines` | True 3-channel RGB-only baseline |
| 2 | `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100` | `rgb_baselines` | RGB+PiD baseline; measures PiD contribution vs #1 |
| 3 | `rgb_v2_mobilenet_v3_large_rgb_pid_r256_f100` | `rgb_backbones` | Backbone capacity variant vs #2 |
| 4 | `rgb_v2_shufflenet_v2_small_rgb_pid_r256_f100` | `rgb_backbones` | Lightweight backbone variant vs #2 |
| 5 | `rgb_v2_shufflenet_v2_large_rgb_pid_r256_f100` | `rgb_backbones` | Larger ShuffleNet variant vs #2 |
| 6 | `rgb_v2_mobilenet_v3_small_rgb_pid_r128_f100` | `rgb_resolutions` | Input-resolution variant vs #2 (256px) |
| 7 | `rgb_v2_mobilenet_v3_small_rgb_pid_r192_f100` | `rgb_resolutions` | Input-resolution variant vs #2 |
| 8 | `rgb_v2_mobilenet_v3_small_rgb_pid_r224_f100` | `rgb_resolutions` | Input-resolution variant vs #2 |
| 9 | `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f10` | `rgb_fractions` | 10% train-fraction variant vs #2 (100%) |
| 10 | `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f25` | `rgb_fractions` | 25% train-fraction variant vs #2 |
| 11 | `rgb_v2_mobilenet_v3_small_rgb_pid_r256_f50` | `rgb_fractions` | 50% train-fraction variant vs #2 |

#2 is the shared baseline for the resolution and training-fraction comparisons (not duplicated). The registry total is exactly **11 RGB** and **5 unchanged AE/hybrid** experiments (`ae_pixel_only`, `ae_feature_small`, `ae_feature_large`, `hybrid_ae_v2_small`, `hybrid_ae_v2_large`). No registered RGB input uses Lab. All IDs are new (`rgb_v2_*`) so no historical output directory can be overwritten.

## Data, artifact and evaluation policy

- Original Parquet data and official split membership are unchanged; model development uses the deduplicated train/validation manifests (`MINOR_DEDUP_MANIFEST_DIR`, dataset version `defactify_v1_deduplicated_split_v1`) without renumbering sample IDs.
- Historical checkpoints and results (including completed Mode A and the partial Lab-dependent Mode B run under `outputs/rgb_ae_deduplicated_audit_retry0w_20261207_093600/`) are preserved untouched. They belong to the pre-redesign pipeline and must not be reported as results of the redesigned matrix. The partial Mode B run must not be resumed.
- Redesigned experiments use new `rgb_v2_*` output identifiers (`outputs/experiments/<experiment_id>/`), so historical outputs cannot be overwritten.
- Test data remains untouched until the separate evaluation stage; no test-split access occurs during development, caching or training.
- Training has not yet started for the redesigned experiment matrix.

## Files and verification

- `src/rgb/input_contract.py`: active channel count/order and input validation.
- `src/rgb/split_dataset.py`: split-aware RGB/RGB+PiD dataset; resize precedes PiD.
- `src/rgb/pid_cache.py`: optional cache, integrity checks, storage preflight, bounded benchmark CLI.
- `src/rgb/branch_b_nqp/pid.py`: approved, unchanged PiD computation.
- `src/training/models.py`: RGB stem expansion, preserving original RGB weights and zero-initializing added channels.
- `src/experiments/registry.py`: exact 11-item active RGB matrix.
- `src/rgb/tests/test_pid_cache.py`: synthetic input, model parity, resize order, cache, manifest, corruption, and test-split guards.

No training, cache construction, or test-split evaluation is implied by these implementation and test commands. Lightweight integration verification (registry resolution, channel contracts, all four backbones, resize-before-PiD, cache guards, runner wiring, manifest reference, output-path isolation) is complete; full training awaits a separate training-launch review.
