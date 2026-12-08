# Training Guide — One-Click Execution & Resource Safety

This guide explains how to run the three independent training pipelines using **VS Code's Run Python File** button, without entering command-line arguments.

---

## 1. Entry Points (Run One Pipeline at a Time)

| Order | Pipeline | File to Open in VS Code | Compute Device | Registered Experiments |
|---|---|---|---|---:|
| **1st** | **Forensics** | [`src/forensics/train_run.py`](../src/forensics/train_run.py) | CPU (4 threads) | 75 |
| **2nd** | **RGB** | [`src/rgb/train_run.py`](../src/rgb/train_run.py) | CUDA (with AMP) / CPU fallback | 11 |
| **3rd** | **Autoencoder (AE)** | [`src/ae/train_run.py`](../src/ae/train_run.py) | CUDA (with AMP) / CPU fallback | 5 |

> **Important:** Each runner is strictly independent. Running one pipeline never launches another. Execute them one at a time and wait for each to finish before starting the next.

---

## 2. How to Run Using VS Code's "Run Python File" Button

1. Open the project folder in VS Code and ensure the `.venv` Python interpreter is selected (`Ctrl+Shift+P` -> `Python: Select Interpreter` -> `.venv/bin/python`).
2. Open one of the three entry-point files (start with `src/forensics/train_run.py`).
3. Click the **Run Python File** (`▶`) button in the top-right corner of the editor.
4. No interactive prompts or CLI arguments are required.

### What the Default Configuration Does

- **Preflight Check:** Verifies required Python packages, dataset manifests (`data/processed/train/`, `data/forensic_dataset/`, `data/defactify/data/`), local pretrained weights (no unexpected downloads), free disk space (`>= 2.0 GB`), write permissions, and available RAM/VRAM before any training begins.
- **Sequential Execution:** Runs all configured experiments for that pipeline one after another (never concurrently).
- **Safe Resume (`RESUME_BY_DEFAULT = True`):** Automatically skips experiments that are already verified as `completed` and may resume incomplete PyTorch/AE experiments from their `last` checkpoint. Do not resume a historical checkpoint if its dataset, manifest, or input contract differs from the active experiment.
- **Validation-Only Evaluation:** Evaluates on the validation split using the project's 3-way validation partition (`3,600` model validation / `2,700` fusion calibration / `2,700` threshold selection). **Test data is never evaluated automatically during training.**

---

## 3. Where Outputs Are Stored

All outputs are written relative to the repository root under `outputs/experiments/<experiment_id>/`:

- `config.json` — Full experiment configuration & compatibility hashes
- `checkpoints/` — Atomic model checkpoints (`best_checkpoint.pt`, `last_checkpoint.pt`, or `real_ae_best.pt` / `ai_ae_best.pt` for AE)
- `training_history.json` — Per-epoch / per-model training & validation history
- `validation_results.json` — Block 4 validation metrics & frozen validation threshold
- `validation_predictions.parquet` — Standardized per-sample predictions (`sample_idx, image_id, split, label_a, label_b, generator_name, raw_score`)
- `experiment_metadata.json` — Status (`running`, `completed`, `failed`), duration, sample counts, RAM/VRAM snapshots
- `train.log` — Detailed execution log

Pipeline-level summaries are saved to:
- `outputs/experiments/forensics_run_summary.json`
- `outputs/experiments/rgb_run_summary.json`
- `outputs/experiments/ae_run_summary.json`

The later read-only training-history audit is stored separately at [`outputs/phase10_training_history_audit_v1/`](../outputs/phase10_training_history_audit_v1/training_dynamics_analysis.md). It root-qualifies repeated run IDs, extracts persisted checkpoint histories, records saved split/per-generator metrics, and links existing prediction files without copying or regenerating them. It is an audit of saved records, not a replacement for the original experiment artifacts.

---

## 4. How to Customize Settings (Top-of-File Configuration)

Each runner has a clearly marked `# USER CONFIGURATION` section near the top of the file:

- **Run only selected experiments:**
  Set `RUN_MODE = "selected"` and list IDs in `SELECTED_EXPERIMENT_IDS = ["..."]` (or `RUN_MODE = "group"` and `SELECTED_GROUP = "..."` for Forensics/RGB).
- **Optional PiD cache:** set `MINOR_PID_CACHE_DIR` only after reviewing `docs/RGB_PIPELINE.md` and passing the `python -m src.rgb.pid_cache preflight` storage gate. Cache construction is train/validation only and is not performed by the training runner.
- **Change batch size (RGB / AE):**
  Adjust `INITIAL_BATCH_SIZE` / `MAX_BATCH_SIZE` in `src/rgb/train_run.py`, or `PIXEL_BATCH_SIZE` / `FEATURE_BATCH_SIZE` in `src/ae/train_run.py`.
- **Change RAM / VRAM / CPU limits:**
  Adjust `MIN_AVAILABLE_RAM_GB` (default `4.0`), `MAX_PROCESS_RAM_GB` (default `8.0`), `MAX_VRAM_FRACTION` (default `0.88`), and `MAX_CPU_THREADS` (default `4`).
- **Disable automatic resume or force overwrite:**
  Set `RESUME_BY_DEFAULT = False` or `OVERWRITE_COMPLETED = True`.

---

## 5. Resuming, Missing Dependencies & Failure Interpretation

- **Resuming an interrupted run:** Simply click **Run Python File** again. Completed experiments with matching configs are skipped (`status: "skipped_completed"`), and incomplete PyTorch/AE experiments resume from their last saved epoch.
- **Missing dependencies (e.g., `catboost`):** Preflight checks all required packages *before* any experiment starts. If `catboost` is missing in `.venv`, install it into `.venv` (`uv pip install catboost` or `.venv/bin/pip install catboost`) before running Forensics.
---

## 6. Standalone Test Evaluation Entry Points (Run After Training)

Once training and validation selection are complete, evaluate the frozen checkpoints on the untouched `test` split in this order:

| Step | Pipeline | File to Open in VS Code | Output Directory |
|---|---|---|---|
| **1** | **Forensics Test** | [`src/forensics/test_run.py`](../src/forensics/test_run.py) | `outputs/evaluation/forensic/<experiment_id>/` |
| **2** | **RGB Test** | [`src/rgb/test_run.py`](../src/rgb/test_run.py) | `outputs/evaluation/rgb/<experiment_id>/` |
| **3** | **AE Test** | [`src/ae/test_run.py`](../src/ae/test_run.py) | `outputs/evaluation/ae/<experiment_id>/` |
| **4** | **Late Fusion Calibrate (Val only)** | `python -m src.fusion.cli ...` | `outputs/fusion/` |
| **5** | **Late Fusion Test** | [`src/fusion/test_run.py`](../src/fusion/test_run.py) | `outputs/evaluation/fusion/<run_name>/` |

Each `test_run.py` has a `# USER CONFIGURATION` block at the top to select the experiment directory (`EXPERIMENT_DIR`) and outputs `metrics.json`, `predictions.parquet`, `per_generator_metrics.csv`, `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `score_distribution.png`, and `report.md`.

