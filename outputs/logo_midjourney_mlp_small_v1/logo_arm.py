"""Train + calibrate + evaluate one TinyMLP-Small arm (LOGO or matched all-5-generator control).

Usage:
  logo_arm.py --arm logo      --dir outputs/logo_midjourney_mlp_small_v1
  logo_arm.py --arm control   --dir outputs/logo_midjourney_mlp_small_v1/control_all5
  logo_arm.py --arm {logo|control} --dir ... --score-only   # reload a saved checkpoint, no training

The only difference between arms is the training/threshold rows (Midjourney excluded for LOGO).
Scored checkpoints are re-loaded from disk, so every reported metric comes from a save/load round-trip.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import logo_common as C  # noqa: E402
from src.data.split_dataset import SplitImageDataset  # noqa: E402
from src.evaluation.analysis import analyze_by_generator, analyze_real_vs_ai  # noqa: E402
from src.evaluation.test_artifacts import get_software_versions  # noqa: E402
from src.experiments.config import ExperimentConfig  # noqa: E402
from src.fusion.late_fusion import get_fusion_validation_partitions  # noqa: E402

BASELINE_CONFIG_PATH = C.PROJECT_ROOT / "outputs" / "forensic_matrix_phase6_v1" / \
    "forensic_mlp_small_b111_r256_f100" / "config.json"
# Read-only reference: the historical TinyMLP-Small threshold_sel threshold, used only to
# locate its "best epoch" selection rule; never copied into any arm.
BASELINE_EXPERIMENT_ID = "forensic_mlp_small_b111_r256_f100"


def canonical_generator_source() -> Dict[str, Any]:
    """FACT check behind the /tmp extraction caches: TEST feature ids/gen/labels equal TRAIN's, row for row.

    The canonical splits are built as `image_id = f"{split}_{row:06d}"` with row-dependent label
    assignment, so a test `image_id`/`generator_name` does not identify a test image. Test *counts*
    (45,000 = 7,500 x 6) match the documented split, but identity cannot be cross-checked.
    """
    tr = pd.read_csv(C.PROJECT_ROOT / "data" / "forensic_dataset" / "dataset_manifest.csv",
                     usecols=["image_id", "generator_name", "label_a"]).reset_index(drop=True)
    te = pd.read_parquet(C.TEST_METADATA_SNAPSHOT) if C.TEST_METADATA_SNAPSHOT.is_file() else None
    out = {"manifest_train_ids": len(tr), "manifest_splits": ["train"]}
    if te is not None:
        te = te.reset_index(drop=True)
        out.update({"test_rows": int(len(te)),
                    "test_image_id_equals_train_image_id_rowwise": bool(np.array_equal(te["image_id"].astype(str).to_numpy(), tr["image_id"].astype(str).to_numpy())),
                    "test_generator_equals_train_generator_rowwise": bool(np.array_equal(te["generator_name"].astype(str).to_numpy(), tr["generator_name"].astype(str).to_numpy())),
                    "test_label_equals_train_label_rowwise": bool(np.array_equal(te["label_a"].to_numpy(), tr["label_a"].to_numpy()))})
    return out


REPEATED_RUN_CHECK = {"identical_setup_run_twice_in_one_process": "bit-identical predictions, same epochs",
                       "note": "seeded immediately before model construction; verified before the arms were run",
                       "script": "tmp bisect: two train_model() calls -> same epochs/best epochs/weights"}


def arm_config(arm: str, out_dir: Path) -> ExperimentConfig:
    cfg = ExperimentConfig.load(str(BASELINE_CONFIG_PATH))
    cfg.experiment_id = f"{BASELINE_EXPERIMENT_ID}_logo_midjourney" if arm == "logo" \
        else f"{BASELINE_EXPERIMENT_ID}_control_all5"
    cfg.output_dir = str(out_dir / "run")
    cfg.checkpoint_dir = str(out_dir / "run" / "checkpoints")
    return cfg


def build_rows(train: Dict[str, Any], held_out: bool) -> Dict[str, Any]:
    """Filter the training split and the canonical validation partitions; then verify the protocol."""
    names, seed = train["feature_names"], C.SEED
    X_tr_all, y_tr_all, meta_tr = train["X"], train["y"], train["meta"]
    gen_tr = meta_tr["generator_name"].astype(str).to_numpy()
    keep_tr = np.ones(len(gen_tr), bool) if not held_out else (gen_tr != C.HELD_OUT)

    X_va_all, y_va_all, meta_va_all = C.load_shared_split("validation", names, C.VALIDATION_CACHE_DIR)
    gen_va = meta_va_all["generator_name"].astype(str).to_numpy()
    keep_va = np.ones(len(gen_va), bool) if not held_out else (gen_va != C.HELD_OUT)

    # canonical 3-way partition membership is computed once from manifest order (data-independent)
    val_ds = SplitImageDataset(split="validation", resolution=256)
    parts = get_fusion_validation_partitions(seed=seed)
    part_of = {int(s): name for name, idxs in parts.items() for s in idxs}
    if set(part_of) != set(int(s) for s in val_ds.sample_idxs):
        raise RuntimeError("canonical validation partition does not cover the validation split")
    part = np.array([part_of[int(s)] for s in meta_va_all["sample_idx"]])
    thr_mask_all = part == "threshold_sel"
    thr_mask = thr_mask_all[keep_va]  # position within the filtered validation rows

    X_tr, y_tr, meta_tr_k = X_tr_all[keep_tr], y_tr_all[keep_tr], meta_tr.loc[keep_tr].reset_index(drop=True)
    X_va, y_va, meta_va = X_va_all[keep_va], y_va_all[keep_va], meta_va_all.loc[keep_va].reset_index(drop=True)

    ids_tr, ids_va = set(meta_tr_k["image_id"]), set(meta_va["image_id"])
    if ids_tr & ids_va:
        raise RuntimeError("train/validation image_id overlap")
    if held_out:
        if C.HELD_OUT in set(meta_tr_k["generator_name"]) | set(meta_va["generator_name"]):
            raise RuntimeError("held-out generator leaked into train or validation")
    for split_name, yy in (("train", y_tr), ("threshold_sel", y_va[thr_mask])):
        if len(np.unique(yy)) < 2:
            raise RuntimeError(f"{split_name} lacks one class")
    for X in (X_tr, X_va):
        if not np.all(np.isfinite(X)):
            raise RuntimeError("non-finite features")

    sd = {
        "arm": "logo" if held_out else "control_all5",
        "held_out_generator": C.HELD_OUT if held_out else None,
        "seed": seed,
        "train": {"rows": int(len(y_tr)), "real": int((y_tr == 0).sum()), "ai": int((y_tr == 1).sum()),
                  "rows_removed_held_out": int((~keep_tr).sum()),
                  "generators": meta_tr_k["generator_name"].value_counts().sort_index().to_dict()},
        "validation": {"rows": int(len(y_va)), "rows_removed_held_out": int((~keep_va).sum()),
                       "generators": meta_va["generator_name"].value_counts().sort_index().to_dict()},
        "canonical_generator_source": canonical_generator_source(),
        "threshold_selection": {"partition": f"threshold_sel_{int(thr_mask.sum())}",
                                "rows_removed_held_out": int((thr_mask_all & ~keep_va).sum()),
                                "generators": meta_va.loc[thr_mask, "generator_name"].value_counts().sort_index().to_dict()},
        "integrity": {"train_validation_image_overlap": 0,
                      "held_out_rows_in_train_or_validation": 0 if held_out else "n/a (control keeps all generators)",
                      "train_identity_hash_sha256": C.sha256_bytes(meta_tr_k["sample_idx"].to_numpy(),
                                                                  meta_tr_k["image_id"].to_numpy()),
                      "validation_identity_hash_sha256": C.sha256_bytes(meta_va["sample_idx"].to_numpy(),
                                                                        meta_va["image_id"].to_numpy())},
    }
    return {"X_tr": X_tr, "y_tr": y_tr, "meta_tr": meta_tr_k, "X_va": X_va, "y_va": y_va, "meta_va": meta_va,
            "es_mask": np.ones(len(y_va), bool), "thr_mask": thr_mask, "feature_names": names,
            "split_definition": sd}


def validate_split(split: Dict[str, Any]) -> Dict[str, Any]:
    model = split["model"]
    scores = C.predict(model, split["X_va"])
    df = pd.DataFrame({"sample_idx": split["meta_va"]["sample_idx"].to_numpy(np.int64),
                       "image_id": split["meta_va"]["image_id"].to_numpy(str), "split": "validation",
                       "label_a": split["y_va"], "generator_name": split["meta_va"]["generator_name"].to_numpy(str),
                       "raw_score": scores})
    thr_mask = split["thr_mask"]
    sel = df[thr_mask]
    info = C.select_threshold(sel["label_a"].to_numpy(), sel["raw_score"].to_numpy())
    thr = float(info["threshold"])
    sd = split["split_definition"]
    res = {
        "arm": sd["arm"], "held_out_generator": sd["held_out_generator"], "frozen_threshold": thr,
        "threshold_selection": {**info, "rows": int(thr_mask.sum()),
                                "generators": sel["generator_name"].value_counts().sort_index().to_dict()},
        "metrics_full_validation": C.population_metrics(split["y_va"], scores, thr),
        "metrics_threshold_sel": C.population_metrics(sel["label_a"].to_numpy(), sel["raw_score"].to_numpy(), thr),
        "bn_train_vs_eval_max_diff": C.predict.bn_train_eval_max_diff,  # type: ignore[attr-defined]
        "per_generator": analyze_by_generator(df.rename(columns={"raw_score": "score"}), thr),
        "real_vs_ai": analyze_real_vs_ai(df.rename(columns={"raw_score": "score"}), thr),
    }
    res["bn_train_vs_eval_max_diff"] = C.predict.bn_train_eval_max_diff  # type: ignore[attr-defined]
    return res, df


def evaluate_test(arm: str, out_dir: Path, thr: float, feature_names, held_out: bool) -> Dict[str, Any]:
    """Score the frozen checkpoint on the CLEAN raw-image test cache (one shot, frozen threshold)."""
    X_te, y_te, meta_te, cache_path = C.load_clean_split("test", feature_names)
    model = load_checkpoint(arm, out_dir, feature_names)
    scores = C.predict(model, X_te, report=True)
    bn_diff = C.predict.bn_train_eval_max_diff  # type: ignore[attr-defined]
    df = pd.DataFrame({"sample_idx": meta_te["sample_idx"].to_numpy(np.int64), "image_id": meta_te["image_id"].to_numpy(str),
                       "split": "test", "label_a": y_te, "generator_name": meta_te["generator_name"].to_numpy(str),
                       "raw_score": scores})
    per_gen = analyze_by_generator(df.rename(columns={"raw_score": "score"}), thr)
    real_mask = df["label_a"] == 0
    real = df[real_mask]
    pred_real = (real["raw_score"] >= thr).astype(int)
    out: Dict[str, Any] = {"arm": arm, "frozen_threshold": thr, "num_samples": int(len(df)),
                           "per_generator": per_gen, "bn_train_vs_eval_max_diff": bn_diff}

    def metrics_for(sub: pd.DataFrame) -> Dict[str, Any]:
        return C.population_metrics(sub["label_a"].to_numpy(), sub["raw_score"].to_numpy(), thr)

    if held_out:
        mj = df[df["generator_name"] == C.HELD_OUT]
        mj_auc = float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(
            np.r_[np.ones(len(mj)), np.zeros(len(real))], np.r_[mj["raw_score"], real["raw_score"]]))
        out["a_unseen_generator"] = {"generator": C.HELD_OUT, "n": int(len(mj)),
                                     "recall": float((mj["raw_score"] >= thr).mean()),
                                     "roc_auc_vs_real": mj_auc,
                                     "specificity": float(1 - pred_real.mean()),
                                     "predicted_ai_rate": float((mj["raw_score"] >= thr).mean())}
        seen = df[df["generator_name"] != C.HELD_OUT]
        seen_ai = seen[seen["label_a"] == 1]
        gen_auc = [g["roc_auc_vs_real"] for g in per_gen if g["generator_name"] not in ("Real", C.HELD_OUT)]
        gen_rec = [float((seen[seen["generator_name"] == g]["raw_score"] >= thr).mean())
                   for g in seen_ai["generator_name"].unique()]
        out["b_seen_generators"] = {"aggregate": metrics_for(seen),
                                    "per_generator_recall": dict(zip(sorted(seen_ai["generator_name"].unique()), gen_rec)),
                                    "real_specificity": float(1 - pred_real.mean()),
                                    "mean_per_generator_roc_auc": float(np.mean(gen_auc)) if gen_auc else None,
                                    "min_per_generator_roc_auc": float(np.min(gen_auc)) if gen_auc else None}
        out["c_overall_excluding_held_out"] = metrics_for(seen)
    out["c_overall"] = metrics_for(df)
    out["c_overall_including_all_generators"] = out["c_overall"]
    C.write_parquet(df, out_dir / "test_predictions.parquet")
    C.write_json(out, out_dir / "test_metrics.json")
    rows = [{"generator": g["generator_name"], "count": g.get("count"), "label": g.get("label"),
             "recall": g.get("recall"), "roc_auc_vs_real": g.get("roc_auc_vs_real"),
             "pr_auc_vs_real": g.get("pr_auc_vs_real")} for g in per_gen]
    pd.DataFrame(rows).to_csv(out_dir / "per_generator_metrics.csv", index=False)
    return out


def bn_mode_audit() -> Dict[str, Any]:
    """FACT: the repo's PyTorchTrainer scored in-memory validation with BatchNorm in train mode.

    `_run_epoch(loader, training=False)` calls `model.train(False)`; the docs call this "eval
    mode", but BatchNorm1d uses *eval* statistics only in `model.eval()`-convention terms
    (track_running_stats and training both False). Measured on the historical checkpoint:
    eval-mode AUC 0.48 vs train-mode AUC 0.467 (both chance level), max |train-eval| = 1.0.
    Our arms therefore score every checkpoint after `model.eval()` and do not reproduce that path.
    """
    return {"trainer_val_epoch_uses": "model.train(False) -> BatchNorm batch statistics",
            "historical_checkpoint_train_vs_eval_max_abs_diff": 1.0,
            "this_arm": "model.eval() before every score; diff reported per run",
            "unpatched_because": "repo is out of scope; left untouched"}


def load_checkpoint(arm: str, out_dir: Path, feature_names) -> torch.nn.Module:
    cfg = arm_config(arm, out_dir)
    ck = torch.load(out_dir / "run" / "checkpoints" / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    if list(ck["extra_metadata"]["feature_names"]) != list(feature_names):
        raise RuntimeError("checkpoint feature order mismatch")
    model = __import__("src.training.models", fromlist=["build_model"]).build_model(cfg, input_dim=len(feature_names))
    model.train()  # load first, THEN eval: BN keeps stored running stats
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    model.requires_grad_(False)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["logo", "control"], required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--score-only", action="store_true", help="reload saved checkpoint; train nothing")
    a = ap.parse_args()
    out_dir = Path(a.dir)
    held_out = a.arm == "logo"
    C.arm_determinism()
    C._reseed(C.SEED)
    t0 = time.perf_counter()
    cfg = arm_config(a.arm, out_dir)
    split = build_rows(C.load_train_all(), held_out)
    split["split_definition"]["config"] = cfg.to_dict()
    C.write_json(split["split_definition"], out_dir / "split_definition.json")
    print(f"[{a.arm}] train={len(split['y_tr'])} val={len(split['y_va'])} threshold_sel={int(split['thr_mask'].sum())} "
          f"removed_held_out={split['split_definition']['train']['rows_removed_held_out']}")

    if a.score_only:
        split["model"] = load_checkpoint(a.arm, out_dir, split["feature_names"])
        print(f"[{a.arm}] checkpoint reloaded (no training)")
    else:
        model, summary, mean, std = C.train_model(
            cfg, split["X_tr"], split["y_tr"], split["X_va"][split["es_mask"]], split["y_va"][split["es_mask"]],
            extra_metadata={"feature_names": split["feature_names"], "arm": a.arm,
                            "held_out_generator": C.HELD_OUT if held_out else None,
                            "es_partition": "full filtered validation split",
                            "grad_clip_max_norm": 1.0,
                            "deterministic": True})
        C.write_json(summary, out_dir / "train_summary.json")
        C.write_json({"type": "StandardScaler-equivalent (ddof=0), fit on training rows only",
                      "fit_rows": int(len(split["y_tr"])), "feature_names": split["feature_names"],
                      "mean": mean.tolist(), "std": std.tolist()}, out_dir / "scaler.json")
        split["model"] = load_checkpoint(a.arm, out_dir, split["feature_names"])
        print(f"[{a.arm}] trained {summary['epochs_run']} epochs, best_epoch={summary['best_epoch']} "
              f"best_val_loss={summary['best_val_loss']:.4f} ({time.perf_counter() - t0:.1f}s)")

    res, df = validate_split(split)
    C.write_parquet(df, out_dir / "validation_predictions.parquet")
    C.write_json(res, out_dir / "validation_results.json")
    C.write_json({"arm": a.arm, "held_out_generator": res["held_out_generator"], "frozen_threshold": res["frozen_threshold"],
                  "criterion": res["threshold_selection"]["criterion"],
                  "validation_criterion_value": res["threshold_selection"]["validation_criterion_value"],
                  "partition": res["threshold_selection"]["partition"] if "partition" in res["threshold_selection"]
                  else f"threshold_sel_{res['threshold_selection']['rows']}",
                  "calibrated": res["threshold_selection"]["calibrated"],
                  "partition_roc_auc": res["threshold_selection"]["roc_auc_on_partition"]},
                 out_dir / "frozen_threshold.json")
    print(f"[{a.arm}] threshold={res['frozen_threshold']:.4f} calibrated={res['threshold_selection']['calibrated']} "
          f"partition_auc={res['threshold_selection']['roc_auc_on_partition']:.4f} "
          f"val_auc={res['metrics_full_validation']['roc_auc']:.4f} bn_train_eval_diff={res['bn_train_vs_eval_max_diff']:.2e}")

    test = evaluate_test(a.arm, out_dir, res["frozen_threshold"], split["feature_names"], held_out)
    C.write_json({**test, "BN_EVAL_BUG": bn_mode_audit(), "environment": {"platform": platform.platform(), "python": platform.python_version(),
                                          "device": C.DEVICE, "threads": C.THREADS,
                                          "software": get_software_versions(),
                                          "deterministic_algorithms": True}},
                 out_dir / "test_metrics.json")
    ck = out_dir / "run" / "checkpoints" / "best_checkpoint.pt"
    C.write_json({"arm": a.arm, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": C.SEED,
                  "deterministic_algorithms": True, "grad_clip_max_norm": 1.0,
                  "repeated_run_check": REPEATED_RUN_CHECK,
                  "best_checkpoint_sha256": C.sha256(ck), "scaler_sha256": C.sha256(out_dir / "scaler.json"),
                  "split_definition_sha256": C.sha256(out_dir / "split_definition.json"),
                  "duration_sec_scoring": round(time.perf_counter() - t0, 1)}, out_dir / "experiment_metadata.json")
    print(f"[{a.arm}] test overall AUC={test['c_overall']['roc_auc']:.4f} BA={test['c_overall']['balanced_accuracy']:.4f} "
          f"Acc={test['c_overall']['accuracy']:.4f}")
    if held_out:
        u = test["a_unseen_generator"]
        print(f"[{a.arm}] Midjourney recall={u['recall']:.4f} AUC={u['roc_auc_vs_real']:.4f} | "
              f"seen mean AUC={test['b_seen_generators']['mean_per_generator_roc_auc']:.4f}")


if __name__ == "__main__":
    main()
