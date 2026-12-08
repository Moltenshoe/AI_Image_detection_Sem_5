# Active RGB Input Pipeline (`src/rgb/`)

The active Block 3 RGB inputs are RGB-only and RGB+PiD. Lab is removed from the active pipeline because its cache storage requirements were impractical for the available hardware and storage (DEC-017). The Block 1 image data, official split membership, labels, and stable sample IDs remain the source of truth. Historical Lab and NQP modules and artifacts are preserved for reproducibility, but Lab is not part of the active dataset, runner, cache, or experiment registry.

## Input contract

- `rgb`: float32 `[3,R,R]`, channels R,G,B. It reads canonical RGB only and does not compute PiD.
- `rgb_pid`: float32 `[6,R,R]`, channels R,G,B,PiD_R,PiD_G,PiD_B.
- `R ∈ {128,192,224,256}`. Canonical preprocessing is unchanged (largest centered square crop, then 256×256 `cv2.INTER_AREA`). `SplitImageDataset` resizes canonical RGB to R before the approved `compute_pid_residual(..., s=0.2)` call.
- Six-channel backbone stems retain original RGB weights and initialize the three PiD-channel weights to zero. Their initial outputs with zero PiD channels match the corresponding RGB model. The RGB-only baseline remains 3-channel.

`RGBSplitDataset` is the split-aware dataset. `RGBDataset` is a train-only compatibility adapter for historical aliases A (RGB) and C (RGB+PiD); aliases B and D are rejected because they require inactive Lab.

## Optional cache (not built by default)

The optional Zarr v2 cache stores only full deduplicated train or validation PiD maps; test is prohibited. It checks stable IDs, labels, active manifest checksum, dataset/preprocessing version, resolution, PiD parameters, completion markers, and per-map SHA-256. Builds use bounded staging (at most eight maps, about 6 MiB at 256px), lossless compression, no-overwrite behavior, and atomic publication. A missing cache uses the exact on-the-fly operator; a configured stale/incomplete/corrupt cache is rejected.

The storage gate counts estimated output plus temporary overhead and protects at least 5 GiB free. Do not build unless this preflight passes and the build itself is authorized.

```bash
# Preflight only: does not read images and does not build a cache.
.venv/bin/python -m src.rgb.pid_cache preflight \
  --split train --resolution 256 --sample-count 41969 \
  --output data/pid_cache/pid_train_r256.zarr

# Build only after successful preflight and separate authorization.
.venv/bin/python -m src.rgb.pid_cache build \
  --split train --resolution 256 \
  --output data/pid_cache/pid_train_r256.zarr

# Bounded integrity/read-throughput sample on an existing cache.
.venv/bin/python -m src.rgb.pid_cache benchmark \
  --cache data/pid_cache/pid_train_r256.zarr --split train \
  --resolution 256 --max-samples 256
```

Set `MINOR_PID_CACHE_DIR` to a directory with the expected `pid_train_r<R>.zarr` and `pid_validation_r<R>.zarr` caches to enable runtime lookup.

## Active registry and tests

`build_default_registry()` contains exactly **11 RGB** configurations:

1. RGB-only MobileNetV3-Small baseline.
2. RGB+PiD MobileNetV3-Small baseline.
3. RGB+PiD MobileNetV3-Large, ShuffleNetV2 small, and ShuffleNetV2 large variants.
4. RGB+PiD MobileNetV3-Small at 128, 192, and 224px (256px shared baseline).
5. RGB+PiD MobileNetV3-Small at 10%, 25%, and 50% train fractions (100% shared baseline).

The five AE/hybrid configurations remain unchanged. No training or test evaluation is initiated by importing or testing these modules.

Run the focused synthetic suite (no project split or image data access):

```bash
.venv/bin/python -m unittest src.rgb.tests.test_pid_cache -v
```

The tests cover input channels/order/shape, resize-before-PiD, PiD parity, RGB weight transfer and zero-added weights, initial output parity for all registered backbone architectures, registry counts/no Lab, train/validation cache round-trip, identity/label and checksum rejection, incomplete/corrupt cache rejection, and test-split build prohibition.
