"""Phase 8 - training-set performance audit for three Phase 7 models."""
from __future__ import annotations
import gc, hashlib, json, os, shutil, sys, time, traceback
from pathlib import Path
from typing import Any, Dict, List
import numpy as np, pandas as pd, psutil, torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[v]="4"
from src.forensics.dataset import ForensicDataset
from src.forensics.branch_f.registry import FeatureRegistry
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import compute_binary_metrics
from src.training.resource_safety import (MemoryGuard, ResourceSafetyPolicy, atomic_write_json,
    atomic_write_parquet, check_disk_space, configure_cpu_threads, validate_prediction_dataframe)

ROOT=PROJECT_ROOT/"outputs/forensic_matrix_phase6_v1"
P7=PROJECT_ROOT/"outputs/phase7_test_evaluation_v1"
OUT=PROJECT_ROOT/"outputs/phase8_train_performance_v1"
MODELS=["forensic_mlp_small_b111_r256_f100","forensic_mlp_large_b111_r256_f100","forensic_xgb_default_b111_pca83_r256_f100"]
COLS=["sample_idx","image_id","split","label_a","label_b","generator_name","raw_score"]
METRICS=["roc_auc","pr_auc","accuracy","balanced_accuracy","precision","recall","f1_score","specificity"]

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

def spec_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, Any]:
    m=compute_binary_metrics(y,s,threshold=thr)
    m["specificity"]=1.0-float(m["fpr_real"])
    return m

def row_from_metrics(m: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    return {f"{prefix}{k}": float(m[k]) for k in METRICS}

def main() -> None:
    for p in (OUT, OUT/"train_predictions"): p.mkdir(parents=True,exist_ok=True)
    configure_cpu_threads(4)
    policy=ResourceSafetyPolicy(min_available_ram_gb=4.0,max_process_ram_gb=8.0,min_free_disk_gb=2.0,max_cpu_threads=4)
    guard=MemoryGuard(policy); guard.check_ram(stage="phase8_preflight"); check_disk_space(str(OUT),min_free_gb=2.0)
    t0=time.time()
    reg_names=list(FeatureRegistry().feature_names)
    man=pd.read_csv(PROJECT_ROOT/"data/forensic_dataset/dataset_manifest.csv")
    tr=man[man.split=="train"].reset_index(drop=True)
    h=hashlib.sha256()
    for s,i in zip(tr.sample_idx.astype(int),tr.image_id.astype(str)): h.update(f"{int(s)}:{i}\n".encode())
    train_hash=h.hexdigest()[:16]
    if len(tr)!=42000 or train_hash!="1c88eebe884096e2": raise RuntimeError(f"training population mismatch: n={len(tr)} hash={train_hash}")
    if tr.image_id.duplicated().any(): raise RuntimeError("duplicate training image IDs")
    base_meta=ForensicDataset(dataset_dir=str(PROJECT_ROOT/"data/forensic_dataset"),feature_names=reg_names,split="train").get_metadata()
    if not (base_meta.image_id.astype(str).values==tr.image_id.astype(str).values).all(): raise RuntimeError("manifest/dataset order mismatch")
    results=[]; comps=[]; verification={"training_population":{"n":42000,"identity_hash":train_hash,"real":7000,"ai":35000,"generators":{k:int(v) for k,v in tr.generator_name.value_counts().items()}},"models":{}}
    for eid in MODELS:
        exp=ROOT/eid
        cfg=json.load(open(exp/"config.json")); vr=json.load(open(exp/"validation_results.json"))
        sel=json.load(open(exp/"selected_features.json"))["features"]
        thr=float(vr["frozen_threshold"]); part=vr.get("threshold_selection",{}).get("partition")
        if part!="threshold_sel_2700": raise RuntimeError(f"{eid}: wrong partition {part}")
        ckpt_path=exp/"checkpoints/best_checkpoint.pt"; ck_hash=sha256(ckpt_path)
        ev=ModelEvaluator(str(exp),checkpoint_name="best_checkpoint.pt",device="cpu")
        em=ev.extra_metadata
        if int(em.get("train_sample_count",-1))!=42000 or em.get("train_identity_hash")!=train_hash: raise RuntimeError(f"{eid}: checkpoint training identity mismatch")
        if list(em.get("feature_names",[]))!=list(sel): raise RuntimeError(f"{eid}: checkpoint feature order mismatch")
        if list(ck["checkpoint_compatibility_key"] if False else []) : pass
        if ev.ckpt.get("checkpoint_compatibility_key")!=cfg.get("checkpoint_compatibility_key"): raise RuntimeError(f"{eid}: compatibility key mismatch")
        pca=em.get("pca_transform")
        if pca is None:
            ds=ForensicDataset(dataset_dir=str(PROJECT_ROOT/"data/forensic_dataset"),feature_names=sel,split="train")
            X=ds.get_features(); y=ds.get_labels().astype(np.int64); meta=ds.get_metadata()
            feat_names=list(sel); transform_diff=None
        else:
            src=list(em.get("source_feature_names") or pca["spec"]["feature_names"])
            ds=ForensicDataset(dataset_dir=str(PROJECT_ROOT/"data/forensic_dataset"),feature_names=src,split="train")
            y=ds.get_labels().astype(np.int64); meta=ds.get_metadata()
            cache=P7/"feature_cache"/f"transformed_train_{pca['cache_key']}.npz"
            alt=PROJECT_ROOT/"outputs/feature_cache"/f"transformed_train_{pca['cache_key']}.npz"
            z=np.load(str(cache if cache.exists() else alt),allow_pickle=False)
            if not np.array_equal(z["sample_idx"],meta.sample_idx.to_numpy(dtype=np.int64)): raise RuntimeError(f"{eid}: PCA cache sample order mismatch")
            if not np.array_equal(z["y"],y): raise RuntimeError(f"{eid}: PCA cache label mismatch")
            X=z["X"].astype(np.float32); feat_names=list(pca["component_names"])
            from src.training.feature_pca import PCATransformer, PCAFitSpec
            raw=ds.get_features(); spec=PCAFitSpec(**pca["spec"]); transformer=PCATransformer.load(str(PROJECT_ROOT/"outputs/feature_cache"),spec)
            Z=transformer.transform(raw); transform_diff=float(np.abs(Z-X).max())
            if transform_diff>1e-5: raise RuntimeError(f"{eid}: PCA transform mismatch {transform_diff}")
            if X.shape[1]!=len(sel): raise RuntimeError(f"{eid}: PCA feature count mismatch")
        if len(meta)!=42000 or len(X)!=42000: raise RuntimeError(f"{eid}: training row count mismatch")
        if int((y==0).sum())!=7000 or int((y==1).sum())!=35000: raise RuntimeError(f"{eid}: training label counts mismatch")
        if meta.sample_idx.duplicated().any() or meta.image_id.duplicated().any(): raise RuntimeError(f"{eid}: duplicate training IDs")
        m=ev.model
        if not isinstance(m, torch.nn.Module) and hasattr(m,"predict_proba"):
            scores=np.asarray(m.predict_proba(X),dtype=np.float64).reshape(-1)
        else:
            m.eval(); bs=max(64,int(cfg["batch_size"])); chunks=[]
            with torch.no_grad():
                for st in range(0,len(X),bs):
                    logits=m(torch.from_numpy(X[st:st+bs]).to(ev.device)); chunks.append(torch.sigmoid(logits).squeeze(-1).cpu().numpy())
            scores=np.concatenate(chunks).astype(np.float64)
        if len(scores)!=42000 or not np.isfinite(scores).all(): raise RuntimeError(f"{eid}: bad scores")
        pred=pd.DataFrame({"sample_idx":meta.sample_idx.to_numpy(dtype=np.int64),"image_id":meta.image_id.astype(str).to_numpy(),"split":"train","label_a":y,"label_b":meta.label_b.to_numpy(dtype=np.int64),"generator_name":meta.generator_name.astype(str).to_numpy(),"raw_score":scores})
        pred=validate_prediction_dataframe(pred[COLS],expected_split="train")
        atomic_write_parquet(pred,str(OUT/"train_predictions"/f"{eid}.parquet"))
        mtr=spec_metrics(y,scores,thr); cm=mtr["confusion_matrix"]
        row={"experiment_id":eid,"architecture":cfg["model_architecture"],"group":cfg.get("group"),"train_fraction":float(cfg["train_fraction"]),"n_train":42000,"n_train_real":7000,"n_train_ai":35000,"feature_count":len(feat_names),"threshold":thr,"threshold_partition":part,"checkpoint_sha256":ck_hash,**row_from_metrics(mtr,""),"tn":int(cm["tn"]),"fp":int(cm["fp"]),"fn":int(cm["fn"]),"tp":int(cm["tp"])}
        results.append(row)
        vp=pd.read_parquet(exp/"validation_predictions.parquet"); vm=spec_metrics(vp.label_a.to_numpy(dtype=np.int64),vp.raw_score.to_numpy(dtype=np.float64),thr)
        tp=pd.read_parquet(P7/"test_predictions"/f"{eid}.parquet"); tm=spec_metrics(tp.label_a.to_numpy(dtype=np.int64),tp.raw_score.to_numpy(dtype=np.float64),thr)
        p7v=pd.read_csv(P7/"validation_vs_test.csv").set_index("experiment_id").loc[eid]
        for k in ("roc_auc","pr_auc","accuracy","balanced_accuracy","precision","recall","f1_score"):
            if abs(float(vm[k])-float(p7v[f"val_{k}_full"]))>1e-9: raise RuntimeError(f"{eid}: validation metric mismatch {k}")
            if abs(float(tm[k])-float(p7v[f"test_{k}"]))>1e-9: raise RuntimeError(f"{eid}: test metric mismatch {k}")
        comp={"experiment_id":eid,"architecture":cfg["model_architecture"],"train_fraction":float(cfg["train_fraction"]),"n_train":42000,"n_validation":int(len(vp)),"n_test":int(len(tp)),"threshold":thr,"checkpoint_sha256":ck_hash}
        for k in METRICS:
            comp[f"train_{k}"]=float(mtr[k]); comp[f"val_{k}"]=float(vm[k]); comp[f"test_{k}"]=float(tm[k])
            comp[f"abs_diff_train_val_{k}"]=abs(float(mtr[k])-float(vm[k])); comp[f"abs_diff_train_test_{k}"]=abs(float(mtr[k])-float(tm[k])); comp[f"abs_diff_val_test_{k}"]=abs(float(vm[k])-float(tm[k]))
        comps.append(comp)
        verification["models"][eid]={"checkpoint_sha256":ck_hash,"compatibility_key":ev.ckpt.get("checkpoint_compatibility_key"),"train_identity_hash":em.get("train_identity_hash"),"feature_count":len(feat_names),"feature_order_match":True,"threshold":thr,"threshold_partition":part,"pca_transform_max_abs_diff":transform_diff,"prediction_rows":len(pred),"unique_sample_ids":int(pred.sample_idx.nunique()),"unique_image_ids":int(pred.image_id.nunique()),"label_counts":{"real":7000,"ai":35000},"finite_scores":True}
        print(f"DONE {eid} AUC={mtr['roc_auc']:.6f} PR={mtr['pr_auc']:.6f} BA={mtr['balanced_accuracy']:.6f}",flush=True)
        gc.collect()
    res=pd.DataFrame(results).sort_values("roc_auc",ascending=False).reset_index(drop=True); res.insert(0,"rank",range(1,len(res)+1))
    res.to_csv(OUT/"train_results.csv",index=False)
    cmp=pd.DataFrame(comps); cmp.to_csv(OUT/"train_vs_validation_vs_test.csv",index=False)
    peak=psutil.Process().memory_info().rss/(1024**3); avail=psutil.virtual_memory().available/(1024**3); disk=shutil.disk_usage(str(OUT)).free/(1024**3)
    summary={"phase":8,"status":"completed","n_models":3,"training_population":{"n":42000,"real":7000,"ai":35000,"identity_hash":train_hash,"fraction":1.0},"runtime_sec":time.time()-t0,"resources":{"peak_process_rss_gb":peak,"available_ram_gb":avail,"free_disk_gb":disk,"cpu_threads":4},"results":results,"comparisons":comps,"verification":verification,"notes":"In-sample training metrics at frozen validation thresholds; no training or tuning performed."}
    atomic_write_json(summary,str(OUT/"evaluation_summary.json"))
    print("COMPLETE",json.dumps({"models":len(results),"runtime_sec":summary["runtime_sec"],"peak_rss_gb":peak,"avail_gb":avail}))

if __name__=="__main__":
    try: main()
    except Exception as e:
        traceback.print_exc(); raise