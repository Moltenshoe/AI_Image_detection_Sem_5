import pandas as pd, numpy as np, json
from scipy.stats import spearmanr
OUT="outputs/phase7_test_evaluation_v1"; ROOT="outputs/forensic_matrix_phase6_v1"
t=pd.read_csv(f"{OUT}/test_results.csv"); v=pd.read_csv(f"{OUT}/validation_vs_test.csv"); g=pd.read_csv(f"{OUT}/generator_metrics.csv")
p6=pd.read_csv(f"{ROOT}/experiment_results.csv")
m=t.merge(p6[["experiment_id","roc_auc_threshold_sel","pr_auc_threshold_sel","roc_auc_full_validation","pr_auc_full_validation"]],on="experiment_id")
run=json.load(open(f"{OUT}/evaluation_summary.json")); ver=json.load(open(f"{OUT}/verification.json"))
F4="{:.4f}"; I0="{:,.0f}"
def md(df, cols, headers, fmts=None):
    fmts=fmts or {}
    lines=["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]
    for _,r in df.iterrows():
        cells=[]
        for c in cols:
            x=r[c]
            if c in fmts: cells.append(fmts[c].format(x))
            else: cells.append(str(x))
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)
def clean(df):
    d=df.copy(); d["representation_label"]=d["representation_label"].astype(str).str.replace("|"," / ",regex=False); return d
tt=clean(t)
top20=tt.head(20)
table_top=md(top20,["test_rank_roc_auc","experiment_id","architecture","representation_label","roc_auc","pr_auc","balanced_accuracy","accuracy","recall","specificity"],["Test rank","Experiment","Model","Representation","ROC-AUC","PR-AUC","Balanced acc.","Accuracy","Recall","Specificity"],{"test_rank_roc_auc":I0,"roc_auc":F4,"pr_auc":F4,"balanced_accuracy":F4,"accuracy":F4,"recall":F4,"specificity":F4})
bottom=tt.tail(5)
table_bottom=md(bottom,["test_rank_roc_auc","experiment_id","architecture","roc_auc","pr_auc","balanced_accuracy","accuracy","recall","specificity"],["Test rank","Experiment","Model","ROC-AUC","PR-AUC","Balanced acc.","Accuracy","Recall","Specificity"],{"test_rank_roc_auc":I0,"roc_auc":F4,"pr_auc":F4,"balanced_accuracy":F4,"accuracy":F4,"recall":F4,"specificity":F4})
prtop=tt.nlargest(5,"pr_auc")
table_pr=md(prtop,["experiment_id","architecture","roc_auc","pr_auc"],["Experiment","Model","ROC-AUC","PR-AUC"],{"roc_auc":F4,"pr_auc":F4})
valtop=m.nlargest(10,"roc_auc_threshold_sel").copy(); valtop["delta"]=valtop.roc_auc-valtop.roc_auc_threshold_sel
table_val=md(valtop,["experiment_id","architecture","roc_auc_threshold_sel","pr_auc_threshold_sel","roc_auc","pr_auc","delta"],["Experiment","Model","Val ROC-AUC","Val PR-AUC","Test ROC-AUC","Test PR-AUC","Delta ROC-AUC"],{"roc_auc_threshold_sel":F4,"pr_auc_threshold_sel":F4,"roc_auc":F4,"pr_auc":F4,"delta":F4})
fam=t.groupby("architecture").agg(n=("roc_auc","size"),auc=("roc_auc","mean"),pr=("pr_auc","mean"),ba=("balanced_accuracy","mean"),acc=("accuracy","mean"),rec=("recall","mean"),spec=("specificity","mean"),best=("roc_auc","max")).reset_index().sort_values("auc",ascending=False)
table_fam=md(fam,["architecture","n","auc","pr","ba","acc","rec","spec","best"],["Model family","N","Mean ROC-AUC","Mean PR-AUC","Mean bal. acc.","Mean accuracy","Mean recall","Mean specificity","Best ROC-AUC"],{"n":I0,"auc":F4,"pr":F4,"ba":F4,"acc":F4,"rec":F4,"spec":F4,"best":F4})
grp=t.groupby("group").agg(n=("roc_auc","size"),auc=("roc_auc","mean"),pr=("pr_auc","mean"),ba=("balanced_accuracy","mean"),acc=("accuracy","mean"),best=("roc_auc","max")).reset_index().sort_values("auc",ascending=False)
table_grp=md(grp,["group","n","auc","pr","ba","acc","best"],["Phase 6 group","N","Mean ROC-AUC","Mean PR-AUC","Mean bal. acc.","Mean accuracy","Best ROC-AUC"],{"n":I0,"auc":F4,"pr":F4,"ba":F4,"acc":F4,"best":F4})
rep=tt.groupby("representation_label").agg(n=("roc_auc","size"),auc=("roc_auc","mean"),pr=("pr_auc","mean"),ba=("balanced_accuracy","mean"),acc=("accuracy","mean"),lo=("roc_auc","min"),hi=("roc_auc","max")).reset_index().sort_values("auc",ascending=False)
table_rep=md(rep,["representation_label","n","auc","pr","ba","acc","lo","hi"],["Representation","N","Mean ROC-AUC","Mean PR-AUC","Mean bal. acc.","Mean acc.","Min AUC","Max AUC"],{"n":I0,"auc":F4,"pr":F4,"ba":F4,"acc":F4,"lo":F4,"hi":F4})
sub=g[g.subgroup.isin(["SD2.1","SDXL","SD3","DALL-E3","Midjourney"])]
gen=sub.groupby("subgroup").agg(n=("experiment_id","size"),auc=("roc_auc","mean"),lo=("roc_auc","min"),hi=("roc_auc","max"),pr=("pr_auc","mean"),rec=("recall","mean"),fpr=("fpr","mean")).reset_index()
gen["worst_count"]=gen.subgroup.map(sub.loc[sub.groupby("experiment_id").roc_auc.idxmin(),"subgroup"].value_counts()).fillna(0).astype(int)
table_gen=md(gen,["subgroup","n","auc","lo","hi","pr","rec","fpr","worst_count"],["Generator","N","Mean ROC-AUC vs Real","Min","Max","Mean PR-AUC","Mean recall","Mean FPR","Worst-in-run count"],{"n":I0,"auc":F4,"lo":F4,"hi":F4,"pr":F4,"rec":F4,"fpr":F4,"worst_count":I0})
gaprows=[]
for label,col in [("ROC-AUC","delta_roc_auc"),("PR-AUC","delta_pr_auc"),("Balanced accuracy","delta_balanced_accuracy"),("Accuracy","delta_accuracy"),("Precision","delta_precision"),("Recall","delta_recall"),("F1","delta_f1_score")]:
    s=v[col]; gaprows.append({"metric":label,"mean":s.mean(),"median":s.median(),"min":s.min(),"max":s.max(),"absmean":s.abs().mean()})
table_gap=md(pd.DataFrame(gaprows),["metric","mean","median","min","max","absmean"],["Metric (test minus validation)","Mean Delta","Median Delta","Min Delta","Max Delta","Mean abs Delta"],{"mean":F4,"median":F4,"min":F4,"max":F4,"absmean":F4})
worst=v.nlargest(10,"auc_drop").merge(t[["experiment_id","roc_auc"]],on="experiment_id")
table_worst=md(worst,["experiment_id","architecture","val_roc_auc_full","test_roc_auc","auc_drop","val_balanced_accuracy_full","test_balanced_accuracy","ba_drop"],["Experiment","Model","Val ROC-AUC","Test ROC-AUC","AUC drop","Val bal. acc.","Test bal. acc.","BA drop"],{"val_roc_auc_full":F4,"test_roc_auc":F4,"auc_drop":F4,"val_balanced_accuracy_full":F4,"test_balanced_accuracy":F4,"ba_drop":F4})
table_full=md(tt,["test_rank_roc_auc","experiment_id","architecture","representation_label","roc_auc","pr_auc","balanced_accuracy","accuracy","recall","specificity"],["#","Experiment","Model","Representation","ROC-AUC","PR-AUC","Bal. acc.","Accuracy","Recall","Specificity"],{"test_rank_roc_auc":I0,"roc_auc":F4,"pr_auc":F4,"balanced_accuracy":F4,"accuracy":F4,"recall":F4,"specificity":F4})
