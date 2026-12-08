# RGB/AE Audit — Blocked Before Training

**Audit date:** 2026-12-07 01:23 IST  
**Status:** BLOCKED — data-integrity decision required.

## Decision and stop reason

No full-scale RGB or AE training, resume, validation run, or final test evaluation was started. A read-only integrity check joined the existing image-scan Parquet artifacts (`outputs/phase4_diagnostics/image_scan.parquet` and `image_scan_strong.parquet`) to stable split-local IDs using `(split, source_file, source_row)`. It verified **12 byte-exact cross-split duplicate groups** (also pixel-exact), comprising **36 train rows, 9 validation rows, and 9 test rows**. At least one identical image is present on both sides of the prescribed training/evaluation boundaries. Per repository `AGENTS.md` leakage stop condition and the request not to alter official splits, training and test evaluation were halted.

Affected IDs and source row locations are recorded in [`cross_split_duplicate_ids.json`](cross_split_duplicate_ids.json). Official split membership and raw/processed dataset artifacts were not changed. No test-set values were used for tuning or selection.

## Scope/state at stop

- RGB: documentation specifies 12 active configurations (MobileNetV3-Small and two ShuffleNetV2 variants across modes A–D); the registry contains a documented deprecated MobileNetV3-Large RGB entry and additional resolution/fraction ablations. Matrix discrepancies were not resolved by silently choosing a new scope.
- AE registry: 5 configurations (pixel-only, feature-only Small/Large, Hybrid v2 Small/Large).
- Existing historical RGB MobileNetV3-Small Mode-A run remains incomplete (9/20 epochs in the inspected checkpoint); it was **not resumed**.
- No newly trained checkpoints, predictions, test metrics, or experiment logs were produced.

## Verification completed (code/data checks only)

- AE unittest suite: **28 passed**.
- RGB unit suites: **30 passed**.
- Scoped modules compile in project `.venv`; `git diff --check` passed.
- Synthetic standard test-artifact smoke check passed; AE reconstruction-error plot schema smoke check passed for pixel, feature, and hybrid. These are software checks, not experimental results.
- The malformed/truncated duplicate summary JSON could not be parsed; row identities were instead reconstructed from the two existing diagnostic Parquet files, with matching join keys and 96,000 rows verified.

## Changes made

Narrow epoch-progress callbacks/logging were added to RGB and AE trainers/runners. Test-artifact code gained full-coverage/finite-score guards, inference timing and checkpoint metadata, and AE per-sample reconstruction-error outputs. Changes were syntax-checked and exercised only with unit/synthetic tests; no full real-data test evaluation occurred. The worktree contained extensive unrelated pre-existing edits/artifacts; these were left untouched.

## To unblock

Make an explicit data-governance decision about the identified duplicates and permitted scientific handling. Do not proceed by silently editing the existing official splits. Once the protocol is explicitly decided, re-audit the resulting authorized inputs, then run RGB before AE sequentially with a new unique output root and use the test split only for final evaluation.
