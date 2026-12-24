"""Clean LOGO benchmark on the verified 42,000-row training parquet (zero extraction drift).

    logo_bench.py --arm logo    --dir outputs/logo_midjourney_mlp_small_v1/logo_midjourney
    logo_bench.py --arm control --dir outputs/logo_midjourney_mlp_small_v1/control_all5
    logo_bench.py --compare       # side-by-side table for whatever arms have results

Same pipeline in both arms; the LOGO arm only removes Midjourney rows from internal train and
from the threshold-calibration slice. Test = the disjoint internal hold-out (20%), frozen.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import logo_arm as ARM  # noqa: E402
import logo_common as C  # noqa: E402
import logo_splits as S  # noqa: E402
from src.evaluation.analysis import analyze_by_generator, analyze_real_vs_ai  # noqa: E402
from src.evaluation.test_artifacts import get_software_versions  # noqa: E402

ROOT = C.PROJECT_ROOT / "outputs" / "logo_midjourney_mlp_small_v1"
ARMS = {"logo": ROOT / "logo_midjourney", "control": ROOT / "control_all5"}


def run_arm(arm: str) -> Dict[str, Any]:
    out = ARMS[arm]
    held_out = arm == "logo"
    C.arm_determinism()
    C._reseed(C.SEED)
    t0 = time.perf_counter()
    cfg = ARM.arm_config(arm, out)
    data = C.load_train_all()
    sd = S.build(data, seed=C.SEED)
    view = S.arm_view(data, sd, held_out)
    thr_pos = view.pop("thr_pos")  # positions inside internal val
    X, y, gen = data["X"], data["y"], data["meta"]["generator_name"].astype(str).to_numpy()
    X_tr, y_tr, X_va, y_va = X[view["train_idx"]], y[view["train_idx"]], X[view["val_idx"]], y[view["val_idx"]]
    assert len(np.intersect1d(view["train_idx"], view["val_idx"])) == 0
    if held_out:
        thr_rows = gen[view["val_idx"]][thr_pos]
        assert C.HELD_OUT not in set(gen[view["train_idx"]]) | set(gen[view["val_idx"]]), "held-out rows leaked into train/val"
        assert C.HELD_OUT not in set(thr_rows), "held-out rows leaked into the threshold slice"
    C.write_json({**{k: v for k, v in sd.items() if k != "rows"}, "arm": arm,
                  "held_out_generator": C.HELD_OUT if held_out else None,
                  "arm_view": {k: v for k, v in view.items() if k not in ("train_idx", "val_idx", "thr_pos")},
                  "row_positions_sha256": {"internal_train": C.sha256_bytes(sd["rows"]["internal_train"], np.array([])),
                                           "internal_val": C.sha256_bytes(sd["rows"]["internal_val"], np.array([])),
                                           "threshold_positions": C.sha256_bytes(thr_pos, np.array([]))},
                  "config": cfg.to_dict(), "split_source": "internal hold-out of the verified training parquet"},
                 out / "split_definition.json")
    print(f"[{arm}] internal_train={len(y_tr)} internal_val={len(y_va)} threshold_slice={len(thr_pos)} "
          f"| train generators {view['train_generators']}")

    model, summary, mean, std = C.train_model(cfg, X_tr, y_tr, X_va, y_va, extra_metadata={
        "feature_names": data["feature_names"], "arm": arm, "benchmark": "internal hold-out of verified parquet",
        "held_out_generator": C.HELD_OUT if held_out else None, "deterministic": True, "grad_clip_max_norm": 1.0})
    C.write_json(summary, out / "train_summary.json")
    C.write_json({"type": "StandardScaler-equivalent (ddof=0), fit on filtered internal train only",
                  "fit_rows": int(len(y_tr)), "feature_names": data["feature_names"],
                  "mean": mean.tolist(), "std": std.tolist()}, out / "scaler.json")
    model = ARM.load_checkpoint(arm, out, data["feature_names"])  # every metric comes from the reloaded file
    print(f"[{arm}] trained {summary['epochs_run']} epochs best_epoch={summary['best_epoch']} "
          f"val_loss={summary['best_val_loss']:.4f} ({time.perf_counter() - t0:.1f}s)")

    s_va = C.predict(model, X_va, report=True)
    bn_diff = C.predict.bn_train_eval_max_diff  # type: ignore[attr-defined]
    sel, sel_scores = thr_pos, s_va[thr_pos]
    info = C.select_threshold(y_va[sel], sel_scores)
    thr = float(info["threshold"])
    df = pd.DataFrame({"sample_idx": data["meta"]["sample_idx"].to_numpy(np.int64)[view["val_idx"]],
                       "image_id": data["meta"]["image_id"].to_numpy(str)[view["val_idx"]],
                       "label_a": y_va, "generator_name": gen[view["val_idx"]], "raw_score": s_va,
                       "in_threshold_slice": np.isin(np.arange(len(y_va)), sel)})
    C.write_parquet(df, out / "holdout_predictions.parquet")
    res = {"arm": arm, "frozen_threshold": thr,
           "threshold_selection": {**info, "rows": int(len(sel)), "generators": C.count_by(gen[view["val_idx"]][sel])},
           "metrics_internal_val": C.population_metrics(y_va, s_va, thr),
           "bn_train_vs_eval_max_diff": bn_diff,
           "per_generator": analyze_by_generator(df.rename(columns={"raw_score": "score"}), thr),
           "real_vs_ai": analyze_real_vs_ai(df.rename(columns={"raw_score": "score"}), thr)}
    C.write_json(res, out / "benchmark_validation.json")
    C.write_json({"arm": arm, "frozen_threshold": thr, "calibrated": info["calibrated"],
                  "partition": f"threshold_slice_{len(sel)}",
                  "validation_criterion_value": info["validation_criterion_value"]}, out / "frozen_threshold.json")
    print(f"[{arm}] threshold={thr:.4f} calibrated={info['calibrated']} slice_AUC={info['roc_auc_on_partition']:.4f} "
          f"val_AUC={res['metrics_internal_val']['roc_auc']:.4f} bn_diff={bn_diff}")

    test = ARM.evaluate_test(arm, out, thr, data["feature_names"], held_out)
    test.update({"split": "internal hold-out (20% of verified training parquet), one-shot, frozen threshold",
                 "environment": {"platform": platform.platform(), "python": platform.python_version(),
                                 "deterministic_algorithms": True, "grad_clip_max_norm": 1.0,
                                 "software": get_software_versions()},
                 "BN_EVAL_BUG": ARM.bn_mode_audit()})
    C.write_json(test, out / "test_metrics.json")
    ck = out / "run" / "checkpoints" / "best_checkpoint.pt"
    C.write_json({"arm": arm, "seed": C.SEED, "best_checkpoint_sha256": C.sha256(ck),
                  "scaler_sha256": C.sha256(out / "scaler.json"),
                  "split_definition_sha256": C.sha256(out / "split_definition.json"),
                  "duration_sec": round(time.perf_counter() - t0, 1)}, out / "experiment_metadata.json")
    print(f"[{arm}] holdout AUC={test['c_overall']['roc_auc']:.4f} BA={test['c_overall']['balanced_accuracy']:.4f} "
          f"Acc={test['c_overall']['accuracy']:.4f}")
    return test


def rescore(arm: str) -> None:
    out, held_out = ARMS[arm], arm == "logo"
    C.arm_determinism()
    thr = json.loads((out / "frozen_threshold.json").read_text())["frozen_threshold"]
    names = C.feature_names_111()
    test = ARM.evaluate_test(arm, out, thr, names, held_out)
    old = load(arm, "test_metrics.json") or {}
    test.update({"split": "raw-image test split (clean cache, verified extraction), frozen threshold",
                 "previous_test_metrics": old,
                 "environment": {**old.get("environment", {}), "deterministic_algorithms": True},
                 "BN_EVAL_BUG": ARM.bn_mode_audit(),
                 "test_feature_source": "clean_cache/test_clean_all111.npz"})
    C.write_json(test, out / "test_metrics.json")
    C.write_json(old, out / "test_metrics_benchmark_holdout.json")
    print(f"[{arm}] clean-test AUC={test['c_overall']['roc_auc']:.4f} BA={test['c_overall']['balanced_accuracy']:.4f} "
          f"Acc={test['c_overall']['accuracy']:.4f}")


def load(arm: str, name: str) -> Optional[Dict[str, Any]]:
    p = ARMS[arm] / name
    return json.loads(p.read_text()) if p.is_file() else None


def compare(out) -> None:
    rows, detail = [], {}
    got = {a: (load(a, "benchmark_validation.json"), load(a, "test_metrics.json")) for a in ARMS}
    for a, (v, t) in got.items():
        if not (v and t):
            continue
        detail[a] = (v, t)
    if not detail:
        print("no arm results yet")
        return
    def cell(a: str, f, fmt: str = "{:.4f}") -> str:
        v, t = detail.get(a, ({}, {}))
        try:
            val = f(v, t)
            if val is None or (isinstance(val, float) and val != val):
                return "n/a"
            return fmt.format(val) if isinstance(val, float) else str(val)
        except (KeyError, TypeError):
            return "—"

    spec = [
        ("Frozen threshold", lambda v, t: t["frozen_threshold"], "{:.4f}"),
        ("Threshold calibrated (LogLoss<ln2)", lambda v, t: str(v["threshold_selection"]["calibrated"]), "{}"),
        ("Hold-out overall ROC-AUC", lambda v, t: t["c_overall"]["roc_auc"]),
        ("Hold-out Balanced Accuracy", lambda v, t: t["c_overall"]["balanced_accuracy"]),
        ("Hold-out Accuracy", lambda v, t: t["c_overall"]["accuracy"]),
        ("Hold-out LogLoss", lambda v, t: t["c_overall"]["log_loss"]),
        ("Real specificity", lambda v, t: t.get("b_seen_generators", {}).get(
            "real_specificity", t["per_generator"][[g["generator_name"] for g in t["per_generator"]].index("Real")]["accuracy"]), "{:.4f}"),
        ("Midjourney recall", lambda v, t: t["a_unseen_generator"]["recall"]),
        ("Midjourney ROC-AUC (vs Real)", lambda v, t: t["a_unseen_generator"]["roc_auc_vs_real"]),
        ("Seen-gen mean ROC-AUC", lambda v, t: t.get("b_seen_generators", {}).get("mean_per_generator_roc_auc",
                                                                   t["c_overall"]["roc_auc"] if "b_seen_generators" not in t else None)),
        ("Seen-gen min ROC-AUC", lambda v, t: t.get("b_seen_generators", {}).get(
            "min_per_generator_roc_auc", min(g["roc_auc_vs_real"] for g in t["per_generator"] if g["generator_name"] != "Real"))),
    ]
    print("\n=== Clean LOGO benchmark: verified training parquet, internal hold-out ===")
    print(f"{'Metric':38s}{'LOGO (Midjourney held out)':>30s}{'Control (all 5)':>20s}")
    for label, f, *fmt in spec:
        print(f"{label:38s}{cell('logo', f, *(fmt or ['{:.4f}'])):>30s}{cell('control', f, *(fmt or ['{:.4f}'])):>20s}")
    for g in C.GENERATORS:
        def gen_auc(a: str) -> float:
            per = {r["generator_name"]: r for r in detail[a][1]["per_generator"]}
            return per[g].get("roc_auc_vs_real")
        def gen_rec(a: str) -> float:
            per = {r["generator_name"]: r for r in detail[a][1]["per_generator"]}
            return per[g].get("recall", per[g].get("accuracy"))
        print(f"  {g:36s}{cell('logo', lambda v, t: gen_auc(a='logo') if g != 'Real' else None, '{:.4f}'):>30s}"
              f"{cell('control', lambda v, t: gen_auc(a='control') if g != 'Real' else None, '{:.4f}'):>20s}")
        print(f"    recall {g:29s}{cell('logo', lambda v, t: gen_rec('logo'), '{:.4f}'):>30s}"
              f"{cell('control', lambda v, t: gen_rec('control'), '{:.4f}'):>20s}")
        rows.append({"generator": g, "logo_roc_auc": gen_auc("logo") if g != "Real" else None,
                     "control_roc_auc": gen_auc("control") if g != "Real" else None,
                     "logo_recall": gen_rec("logo"), "control_recall": gen_rec("control")})
    table = []
    for label, f, *fmt in spec:
        table.append({"metric": label, "logo": cell("logo", f, *(fmt or ["{:.4f}"])),
                      "control": cell("control", f, *(fmt or ["{:.4f}"]))})
    C.write_json({"benchmark": "clean internal hold-out of verified 42k parquet", "summary": table,
                  "per_generator": rows, "arms": {a: {"validation": detail[a][0]["metrics_internal_val"],
                                                     "threshold": detail[a][1]["frozen_threshold"]}
                                                    for a in detail}}, out / "comparison_logo_vs_control.json")
    pd.DataFrame(rows).to_csv(out / "comparison_logo_vs_control.csv", index=False)
    lines = [f"{r['metric']}|{r['logo']}|{r['control']}" for r in table]
    (out / "comparison_logo_vs_control.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[compare] wrote {out / 'comparison_logo_vs_control.json'} (+ .csv, .txt)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["logo", "control"])
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--rescore", action="store_true",
                    help="score the saved checkpoints on the clean raw-image test cache only (no training)")
    a = ap.parse_args()
    if a.compare:
        compare(ROOT)
        return
    if a.rescore:
        rescore(a.arm or "logo")
        return
    if a.arm:
        run_arm(a.arm)


if __name__ == "__main__":
    main()
