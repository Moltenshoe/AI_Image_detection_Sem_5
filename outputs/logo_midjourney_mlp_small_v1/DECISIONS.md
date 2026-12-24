# DECISIONS — LOGO Midjourney (TinyMLP-Small), experiment-local log

Scope: decisions taken for `outputs/logo_midjourney_mlp_small_v1/`. None of these change the repo-level
`DECISIONS.md`; any conflict with it would have been raised instead. Tagged per AGENTS.md §7.

## DEC-LOGO-001 (FACT/PROBLEM) — shared validation/test caches are unusable

`outputs/feature_cache/forensic_validation_r256_all111.npz` and the phase-7 test `.npz` correlate ≈ 0 per column
with the training features, resolve no rows to any training image, and sit at AUC 0.499 under logistic
regression. They were left untouched; the experiment moved to the verified training parquet (DEC-LOGO-002).

## DEC-LOGO-002 (DECISION) — benchmark on the verified 42k parquet, 80/20 stratified hold-out

Seed 42, stratified by generator: internal train 33,600 / hash-disjoint hold-out 8,400 (1,400 per generator).
The threshold is frozen on a stratified 30 % slice of the hold-out's internal-val part. Same pipeline for both
arms; the LOGO arm removes Midjourney from internal train and from the threshold slice.

## DEC-LOGO-003 (DECISION) — clean val/test caches rebuilt from raw images inside this folder

`clean_cache/*.npz`, built with the exact extraction path that produced the training parquet (verified
bit-for-bit on 20 images; historical checkpoint reproduces its stored 0.9909 AUC on the clean validation cache).
Used only for the Part 2 cross-check.

## DEC-LOGO-004 (FACT/PROBLEM) — Part 2 is not leak-free

Raw Defactify validation/test folders overlap with the training source images (≈ 97 % per-row correspondence;
only 9 exact duplicates, all benign constant Real vectors). Part 2 therefore measures the same task as Part 1
and is reported as a replication, not as an independent test. **Part 1 (hash-disjoint 8,400-row hold-out) is the
primary leak-free benchmark.**

## DEC-LOGO-005 (PROBLEM → FIX) — temporary restore of a 4 MB pre-existing cache file

During the first (invalidated) run the validation feature cache
`outputs/feature_cache/forensic_validation_r256_all111.npz` (4 MB, pre-existing) was briefly removed from the
shared cache directory while I probed an alternative feature source, and was then **restored in place**.

- Restore fidelity: the restored copy was verified **byte-identical** (md5 `510d7c5706d5f51366727d85cf573996`)
  to the version that had been there and to the copy I held; no other file in `outputs/feature_cache/` changed.
  The probe afterwards treated that file strictly **read-only** (no writes, no re-extraction).
- FIX: after this log, the experiment never writes outside `outputs/logo_midjourney_mlp_small_v1/`; the arms read
  pre-existing caches read-only and rebuild anything they need inside this folder (`clean_cache/`).
- Convention going forward: do not remove shared cache files even transiently; copy them into the experiment
  folder if a variant is needed.

## DEC-LOGO-006 (FACT → FIX) — generated cache files removed

The first run wrote four untracked files into `outputs/feature_cache/`
(`forensic_test_r256_006cc6f22673f6cf.{npz,json}`, `forensic_test_r256_all111.{npz,json}`, 20:59). They were
verified untracked and deleted on request (the experiment now reads `phase7_test_evaluation_v1/feature_cache/`
read-only or `clean_cache/`). `git status` shows no modified or deleted tracked files.
