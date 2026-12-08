# Deduplicated Split Integrity Report — v1

Created: 2026-12-07T01:50:54+0530

## Method

All source images were hashed using original file bytes, decoded RGB pixels (including dimensions), and canonical 256×256 RGB bytes from the project's unchanged preprocessing pipeline. Duplicate groups are the transitive closure of exact matches in any hash family. Selection priority is train, then validation, then test; ties retain the lowest stable split-local sample_idx. IDs are not renumbered.

No raw Parquet, processed source, official split definition, or historical experiment artifact was modified.

## Counts

| Split | Source | Retained | Excluded | Retained real | Retained AI |
|---|---:|---:|---:|---:|---:|
| train | 42000 | 41969 | 31 | 7000 | 34969 |
| validation | 9000 | 8991 | 9 | 1500 | 7491 |
| test | 45000 | 44988 | 12 | 7500 | 37488 |

Duplicate groups: 19. Excluded rows: 52.

## Outputs

- `all_samples.parquet`: source rows with stable IDs and all fingerprints.
- `retained_samples.parquet`, `excluded_samples.parquet`.
- `<split>_retained.parquet` and `<split>_excluded.parquet` for each official split.
- `duplicate_groups.json`: canonical sample and group membership/exclusion reasons.
- `integrity_report.json`: machine-readable summary.
