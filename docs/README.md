# Documentation Index

## Architecture

- `ARCHITECTURE.md` — system-level four-block architecture
- `BLOCK_1_DATA_PIPELINE.md` — dataset and canonical preprocessing
- `BLOCK_2_DUAL_PIPELINE.md` — Block 2 three-pathway architecture (Forensics, RGB, AE interface)
- `BLOCK_3_MODELS.md` — Block 3 model pathways and post-hoc late fusion
- `BLOCK_4_EVALUATION.md` — Block 4 evaluation framework and protocols
- `EXPERIMENTAL_PROTOCOL.md` — experimental factors and reproducibility
- `TRAINING_GUIDE.md` — one-click execution and resource-safety guide

## Forensic pipeline

- `FORENSIC_PIPELINE.md` — forensic architecture, candidate/selection workflow, and Block 3 models
- `BRANCH_A_FREQUENCY.md`
- `BRANCH_B_WAVELET.md`
- `BRANCH_C_TEXTURE.md`
- `BRANCH_D_RESIDUAL.md`
- `BRANCH_E_JPEG.md`

## RGB pipeline

- `RGB_PIPELINE.md` — active RGB/RGB+PiD inputs, optional cache, experiment matrix and Block 3/4 integration (historical Lab retained but inactive)

## Autoencoder (AE) pipeline

- `AE_PIPELINE.md` — Dual Pixel CAE, Feature AE (frozen MobileNetV3), Hybrid AE v2, and fusion interface

## Feature selection

- `FEATURE_ANALYSIS_SELECTION.md`

## Scientific controls

- `SCIENTIFIC_CONTROLS.md`
- `RESEARCH_REFERENCES.md`

## Status & Audits

- `PROJECT_STATUS.md` — high-level project status and completed/pending tracker
- `BRANCH_E_AUDIT_STATE.MD` — Branch E scientific and code audit checkpoint
- `MODULE_MAP.md` — comprehensive module inventory and architectural registry
- [`../outputs/phase7_test_evaluation_v1/final_report.md`](../outputs/phase7_test_evaluation_v1/final_report.md) — full 75-experiment forensic test evaluation
- [`../outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md`](../outputs/phase9_training_dynamics_audit_v1/PHASE9_REPORT.md) — training dynamics, generalisation, error complementarity and documentation audit
- [`../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md`](../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md) — root-qualified saved histories, configurations, and split/per-generator metric audit across 123 runs
- [`../outputs/phase10_training_history_audit_v1/missing_data_report.md`](../outputs/phase10_training_history_audit_v1/missing_data_report.md) — coverage gaps, unreliable records, and unavailable training dynamics

## Research & Verification Reports

- `research/BRANCH_E_JPEG_RESEARCH.md` — literature analysis and design rationale for Branch E
- `research/BRANCH_F_FEATURE_ANALYSIS_AND_SELECTION.md` — comprehensive report on 111-feature analysis and mRMR selection
- `research/BRANCH_F_VERIFICATION.md` — audit and verification log for Branch F
- `research/FORENSIC_FEATURE_ANALYSIS_AUDIT.md` — feature analysis execution and artifact audit

The root `README.md` is the public project overview. Detailed implementation information belongs in this directory.

