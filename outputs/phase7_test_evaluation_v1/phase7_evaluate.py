"""Phase 7 - sequential final test evaluation of the 75 Phase 6 forensic experiments."""
from __future__ import annotations

import argparse, gc, json, logging, os, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "4"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import psutil
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import compute_binary_metrics
from src.evaluation.visualizations import plot_confusion_matrix
from src.training.resource_safety import (
    MemoryGuard, ResourceLimitError, ResourceSafetyPolicy, atomic_write_json,
    atomic_write_parquet, check_disk_space, configure_cpu_threads, validate_prediction_dataframe,
)

ROOT = PROJECT_ROOT / "outputs/forensic_matrix_phase6_v1"
OUT = PROJECT_ROOT / "outputs/phase7_test_evaluation_v1"
CACHE = OUT / "feature_cache"
THRESHOLD_PARTITION = "threshold_sel_2700"
EXPECTED_N = 45000
GEN_ORDER = ["Real", "SD2.1", "SDXL", "SD3", "DALL-E3", "Midjourney"]
AI_GENS = GEN_ORDER[1:]
log = logging.getLogger("phase7")


def setup_logging() -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(OUT / "evaluation.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.handlers = [fh, sh]


def write_json(path: Path, obj: Any) -> None:
    atomic_write_json(obj, str(path))


def parse_repr(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw)
    except Exception:
        return {}


def repr_label(raw: str) -> str:
    d = parse_repr(raw)
    if not d:
        return str(raw)
    branches = d.get("branches")
    pca = d.get("pca")
    budget = d.get("budget")
    if branches is None and budget is not None:
        base = "Full111" if int(budget) == 111 else f"Budget{int(budget)}"
    elif branches is not None:
        base = "Branches_" + "".join(branches)
    else:
        base = "unknown"
    if pca:
        base += f"|PCA{int(pca['n_components'])}"
    return base


def safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return None if np.isnan(v) else v


def real_subset_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, Any]:
    n = int(len(y))
    pred = s >= thr
    tn = int((~pred).sum()); fp = int(pred.sum())
    return {"n": n, "n_real": n, "n_ai": 0, "tn": tn, "fp": fp, "fn": 0, "tp": 0,
            "accuracy": tn / n, "balanced_accuracy": None, "precision": None, "recall": None,
            "f1": None, "roc_auc": None, "pr_auc": None, "fpr": fp / n, "fnr": None,
            "specificity": tn / n, "mean_score": float(s.mean()),
            "note": "single-class (real) subset; AUC/BA/precision/recall/F1 undefined"}


def ai_subset_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, Any]:
    n = int(len(y))
    pred = s >= thr
    tp = int(pred.sum()); fn = int((~pred).sum())
    return {"n": n, "n_real": 0, "n_ai": n, "tn": 0, "fp": 0, "fn": fn, "tp": tp,
            "accuracy": tp / n, "balanced_accuracy": None, "precision": None, "recall": tp / n,
            "f1": None, "roc_auc": None, "pr_auc": None, "fpr": None, "fnr": fn / n,
            "specificity": None, "mean_score": float(s.mean()),
            "note": "single-class (AI) subset; AUC/BA/precision/specificity undefined"}


def gen_vs_real_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, Any]:
    m = compute_binary_metrics(y, s, threshold=thr)
    return {"n": int(m["num_samples"]), "n_real": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
            "tn": int(m["confusion_matrix"]["tn"]), "fp": int(m["confusion_matrix"]["fp"]),
            "fn": int(m["confusion_matrix"]["fn"]), "tp": int(m["confusion_matrix"]["tp"]),
            "accuracy": float(m["accuracy"]), "balanced_accuracy": float(m["balanced_accuracy"]),
            "precision": float(m["precision"]), "recall": float(m["recall"]), "f1": float(m["f1_score"]),
            "roc_auc": safe_float(m["roc_auc"]), "pr_auc": safe_float(m["pr_auc"]),
            "fpr": float(m["fpr_real"]), "fnr": float(m["fnr_ai"]),
            "specificity": 1.0 - float(m["fpr_real"]), "mean_score": float(s.mean()),
            "note": "generator vs real pooled comparison (7,500 + 7,500)"}


def evaluate_one(exp_id: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    exp_dir = ROOT / exp_id
    t0 = time.time()
    val_res = json.loads((exp_dir / "validation_results.json").read_text(encoding="utf-8"))
    part = val_res.get("threshold_selection", {}).get("partition")
    if part != THRESHOLD_PARTITION:
        raise RuntimeError(f"{exp_id}: threshold partition {part!r} != {THRESHOLD_PARTITION!r}")
    thr = float(val_res["frozen_threshold"])
    evaluator = ModelEvaluator(str(exp_dir), checkpoint_name="best_checkpoint.pt", device="cpu")
    if evaluator.config.pipeline != "forensic":
        raise RuntimeError(f"{exp_id}: pipeline {evaluator.config.pipeline!r}")
    ckpt_names = list(evaluator.extra_metadata.get("feature_names") or [])
    sel_names = list(json.loads((exp_dir / "selected_features.json").read_text(encoding="utf-8"))["features"])
    if ckpt_names != sel_names:
        raise RuntimeError(f"{exp_id}: checkpoint feature order != selected_features.json")
    df_raw, input_dim = evaluator._predict_split("test", max_samples=None, num_workers=0, feature_cache_dir=str(CACHE))
    if input_dim != len(sel_names):
        raise RuntimeError(f"{exp_id}: feature count {input_dim} != selected {len(sel_names)}")
    cols = ["sample_idx","image_id","split","label_a","label_b","generator_name","raw_score"]
    pred_df = df_raw.rename(columns={"score": "raw_score"})[cols]
    pred_df = validate_prediction_dataframe(pred_df, expected_split="test")
    if len(pred_df) != EXPECTED_N:
        raise RuntimeError(f"{exp_id}: predictions {len(pred_df)} != {EXPECTED_N}")
    if pred_df["sample_idx"].duplicated().any() or pred_df["image_id"].duplicated().any():
        raise RuntimeError(f"{exp_id}: duplicate sample_idx/image_id in test predictions")
    if not np.isfinite(pred_df["raw_score"].to_numpy(dtype=np.float64)).all():
        raise RuntimeError(f"{exp_id}: non-finite raw scores")
    labels = pred_df["label_a"].to_numpy(dtype=np.int64)
    scores = pred_df["raw_score"].to_numpy(dtype=np.float64)
    gens = pred_df["generator_name"].astype(str).to_numpy()
    metrics = compute_binary_metrics(labels, scores, threshold=thr)
    metrics["specificity"] = 1.0 - float(metrics["fpr_real"])
    atomic_write_parquet(pred_df, str(OUT / "test_predictions" / f"{exp_id}.parquet"))
    plot_confusion_matrix(metrics["confusion_matrix"]["matrix"],
                          str(OUT / "confusion_matrices" / f"{exp_id}.png"),
                          title=f"{exp_id} - test (thr={thr:.4f})")

    gm_rows: List[Dict[str, Any]] = []
    for group in GEN_ORDER[1:]:
        mask = gens == group
        r = gen_vs_real_metrics(labels[mask | (gens == "Real")], scores[mask | (gens == "Real")], thr)
        r.update({"experiment_id": exp_id, "subgroup": group,
                  "architecture": meta["architecture"], "group": meta["group"]})
        gm_rows.append(r)
    r = real_subset_metrics(labels[labels == 0], scores[labels == 0], thr)
    r.update({"experiment_id": exp_id, "subgroup": "Real",
              "architecture": meta["architecture"], "group": meta["group"]})
    gm_rows.append(r)
    r = ai_subset_metrics(labels[labels == 1], scores[labels == 1], thr)
    r.update({"experiment_id": exp_id, "subgroup": "AI (all)",
              "architecture": meta["architecture"], "group": meta["group"]})
    gm_rows.append(r)

    vp = pd.read_parquet(exp_dir / "validation_predictions.parquet")
    vmetrics = compute_binary_metrics(vp["label_a"].to_numpy(dtype=np.int64),
                                      vp["raw_score"].to_numpy(dtype=np.float64), threshold=thr)
    vmetrics["specificity"] = 1.0 - float(vmetrics["fpr_real"])

    test_metrics = {
        "roc_auc": float(metrics["roc_auc"]), "pr_auc": float(metrics["pr_auc"]),
        "accuracy": float(metrics["accuracy"]), "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "precision": float(metrics["precision"]), "recall": float(metrics["recall"]),
        "f1_score": float(metrics["f1_score"]), "tn": int(metrics["confusion_matrix"]["tn"]),
        "fp": int(metrics["confusion_matrix"]["fp"]), "fn": int(metrics["confusion_matrix"]["fn"]),
        "tp": int(metrics["confusion_matrix"]["tp"]), "fpr": float(metrics["fpr_real"]),
        "fnr": float(metrics["fnr_ai"]), "specificity": float(metrics["specificity"]),
        "num_samples": int(metrics["num_samples"]), "threshold": float(thr),
    }
    row = {"experiment_id": exp_id, "architecture": meta["architecture"], "group": meta["group"],
           "representation": meta["representation"], "representation_label": repr_label(meta["representation"]),
           "train_fraction": float(meta["train_fraction"]), "feature_count": int(meta["feature_count"]),
           "threshold": float(thr), **test_metrics}

    cmp_row: Dict[str, Any] = {"experiment_id": exp_id, "architecture": meta["architecture"],
                               "group": meta["group"], "representation_label": row["representation_label"],
                               "threshold": float(thr)}
    for k in ["roc_auc","pr_auc","accuracy","balanced_accuracy","precision","recall","f1_score"]:
        cmp_row[f"val_{k}_full"] = float(vmetrics[k])
        cmp_row[f"test_{k}"] = float(test_metrics[k])
        cmp_row[f"delta_{k}"] = float(test_metrics[k] - vmetrics[k])
        cmp_row[f"abs_delta_{k}"] = abs(float(test_metrics[k] - vmetrics[k]))
    vm = val_res["metrics"]
    cmp_row["val_roc_auc_threshold_sel"] = float(vm["roc_auc"])
    cmp_row["val_pr_auc_threshold_sel"] = float(vm["pr_auc"])
    cmp_row["delta_threshold_sel_roc_auc"] = float(test_metrics["roc_auc"] - vm["roc_auc"])
    cmp_row["delta_threshold_sel_pr_auc"] = float(test_metrics["pr_auc"] - vm["pr_auc"])
    cmp_row["auc_drop"] = float(vmetrics["roc_auc"] - test_metrics["roc_auc"])
    cmp_row["pr_drop"] = float(vmetrics["pr_auc"] - test_metrics["pr_auc"])
    cmp_row["ba_drop"] = float(vmetrics["balanced_accuracy"] - test_metrics["balanced_accuracy"])
    cmp_row["substantial_degradation"] = bool(cmp_row["auc_drop"] >= 0.03 or cmp_row["ba_drop"] >= 0.03)

    exp_out = OUT / "per_experiment" / exp_id
    exp_out.mkdir(parents=True, exist_ok=True)
    write_json(exp_out / "metrics.json", {
        "experiment_id": exp_id, "checkpoint": str(evaluator.checkpoint_path),
        "checkpoint_compatibility_key": evaluator.ckpt.get("checkpoint_compatibility_key"),
        "threshold": float(thr), "threshold_partition": part, "feature_count": int(input_dim),
        "test": test_metrics, "per_generator": gm_rows, "validation_comparison": cmp_row,
        "duration_sec": float(time.time() - t0),
    })
    pd.DataFrame(gm_rows).to_csv(exp_out / "per_generator_metrics.csv", index=False)
    write_json(exp_out / "validation_comparison.json", cmp_row)
    return {"row": row, "cmp": cmp_row, "gen": gm_rows, "metrics": metrics,
            "duration_sec": float(time.time() - t0), "val_metrics": vmetrics}


def snapshot(guard: MemoryGuard) -> Dict[str, Any]:
    snap = guard.snapshot()
    snap["cpu_percent"] = float(psutil.cpu_percent(interval=None))
    snap["load_1m"] = float(os.getloadavg()[0])
    snap["disk_free_gb"] = round(shutil.disk_usage(str(PROJECT_ROOT)).free / (1024**3), 3)
    try:
        out = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],
                                      stderr=subprocess.DEVNULL, text=True, timeout=3).strip().splitlines()[0].split(",")
        snap["gpu_mem_used_mb"] = float(out[0]); snap["gpu_mem_total_mb"] = float(out[1]); snap["gpu_util_pct"] = float(out[2])
    except Exception:
        snap["gpu_mem_used_mb"] = None
    return snap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    for p in (OUT, OUT / "test_predictions", OUT / "confusion_matrices", OUT / "per_experiment"):
        p.mkdir(parents=True, exist_ok=True)
    setup_logging()
    configure_cpu_threads(4)
    policy = ResourceSafetyPolicy(min_available_ram_gb=4.0, max_process_ram_gb=8.0,
                                  min_free_disk_gb=2.0, max_cpu_threads=4)
    guard = MemoryGuard(policy)
    guard.check_ram(stage="phase7_preflight")
    check_disk_space(str(OUT), min_free_gb=2.0)

    src = pd.read_csv(ROOT / "experiment_results.csv").sort_values("experiment_id").reset_index(drop=True)
    if args.limit:
        src = src.head(args.limit)
    meta_by_id = src.set_index("experiment_id").to_dict("index")
    ids = list(meta_by_id)
    total = len(ids)

    state: Dict[str, Any] = {"status": "running", "completed": 0, "failed": 0, "total": total,
                             "current": None, "started_at": time.time(), "last_metrics": None,
                             "peak_process_rss_gb": 0.0, "min_available_ram_gb": 999.0,
                             "min_free_disk_gb": 999.0, "stop_reason": None}
    state_lock = threading.Lock()
    stop_flag = threading.Event()

    def monitor() -> None:
        with open(OUT / "system_monitor.log", "a", encoding="utf-8") as f:
            f.write(f"# phase7 monitor start {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            while not stop_flag.wait(15):
                try:
                    snap = snapshot(guard)
                    avail = snap["sys_available_ram_mb"] / 1024.0
                    rss = snap["process_rss_mb"] / 1024.0
                    disk = snap.get("disk_free_gb", 999.0)
                    with state_lock:
                        state["peak_process_rss_gb"] = max(state["peak_process_rss_gb"], rss)
                        state["min_available_ram_gb"] = min(state["min_available_ram_gb"], avail)
                        state["min_free_disk_gb"] = min(state["min_free_disk_gb"], disk)
                        write_json(OUT / "progress.json", state)
                        cur = state["current"]
                    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
                    f.write(f"{ts} avail_RAM={avail:.2f}GB rss={rss:.2f}GB "
                            f"cpu={snap['cpu_percent']:.1f}% load={snap.get('load_1m',0):.2f} disk_free={disk:.2f}GB "
                            f"gpu=[{snap.get('gpu_mem_used_mb')},{snap.get('gpu_mem_total_mb')},{snap.get('gpu_util_pct')}] "
                            f"current={cur} OK\n")
                    f.flush()
                    if avail < 4.0 or rss > 8.0 or disk < 2.0:
                        with state_lock:
                            state["stop_reason"] = f"resource limit: avail={avail:.2f}GB rss={rss:.2f}GB disk={disk:.2f}GB"
                            state["status"] = "stopping"
                        (OUT / "STOP_REQUESTED").write_text(state["stop_reason"], encoding="utf-8")
                        log.error("STOP REQUESTED: %s", state["stop_reason"])
                        return
                except Exception as exc:
                    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} monitor_error={exc}\n"); f.flush()

    mon_thread = threading.Thread(target=monitor, daemon=True)
    mon_thread.start()
    test_rows: List[Dict[str, Any]] = []
    cmp_rows: List[Dict[str, Any]] = []
    gen_rows: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    t_start = time.time()

    def flush() -> None:
        if test_rows:
            tr = pd.DataFrame(test_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
            tr.insert(0, "test_rank_roc_auc", range(1, len(tr) + 1))
            tr.to_csv(OUT / "test_results.csv", index=False)
        if cmp_rows:
            pd.DataFrame(cmp_rows).to_csv(OUT / "validation_vs_test.csv", index=False)
        if gen_rows:
            pd.DataFrame(gen_rows).to_csv(OUT / "generator_metrics.csv", index=False)

    for i, exp_id in enumerate(ids, 1):
        if stop_flag.is_set():
            break
        with state_lock:
            state["current"] = exp_id; state["current_index"] = i
            write_json(OUT / "progress.json", state)
        log.info("[%d/%d] START %s", i, total, exp_id)
        guard.check_ram(stage=f"pre_{exp_id}")
        check_disk_space(str(OUT), min_free_gb=2.0)
        try:
            res = evaluate_one(exp_id, meta_by_id[exp_id])
            test_rows.append(res["row"]); cmp_rows.append(res["cmp"]); gen_rows.extend(res["gen"])
            with state_lock:
                state["completed"] += 1
                state["last_metrics"] = {k: res["row"][k] for k in ("experiment_id","roc_auc","pr_auc","balanced_accuracy")}
                state["last_duration_sec"] = res["duration_sec"]
            flush()
            log.info("[%d/%d] DONE %s | AUC=%.5f PR=%.5f BA=%.5f | %.2fs",
                     i, total, exp_id, res["row"]["roc_auc"], res["row"]["pr_auc"],
                     res["row"]["balanced_accuracy"], res["duration_sec"])
        except ResourceLimitError as exc:
            log.error("[%d/%d] RESOURCE STOP %s: %s", i, total, exp_id, exc)
            with state_lock:
                state["status"] = "stopped"; state["stop_reason"] = str(exc)
            break
        except Exception as exc:
            tb = traceback.format_exc()
            log.error("[%d/%d] FAILED %s: %s\n%s", i, total, exp_id, exc, tb)
            failed.append({"experiment_id": exp_id, "error": str(exc), "traceback": tb})
            with state_lock:
                state["failed"] += 1
            write_json(OUT / "failed_experiments.json", failed)
            if not test_rows:
                log.error("First experiment failed; aborting rather than cascading.")
                with state_lock:
                    state["status"] = "aborted"; state["stop_reason"] = f"first experiment failed: {exp_id}"
                break
        finally:
            gc.collect()
        flush()

    elapsed = time.time() - t_start
    with state_lock:
        if state["status"] == "running":
            state["status"] = "completed"
        state["elapsed_sec"] = elapsed; state["finished_at"] = time.time()
        write_json(OUT / "progress.json", state)
    stop_flag.set()
    mon_thread.join(timeout=5)
    summary = {"total_requested": total, "completed": len(test_rows), "failed": len(failed),
               "not_started": total - len(test_rows) - len(failed), "elapsed_sec": elapsed,
               "status": state["status"], "failed_experiments": failed, "resources": {
                   "peak_process_rss_gb": state["peak_process_rss_gb"],
                   "min_available_ram_gb": state["min_available_ram_gb"],
                   "min_free_disk_gb": state["min_free_disk_gb"]}}
    write_json(OUT / "evaluation_summary.json", summary)
    log.info("EVALUATION FINISHED: %s", json.dumps({k: summary[k] for k in ("total_requested","completed","failed","not_started","elapsed_sec","status")}))


if __name__ == "__main__":
    main()