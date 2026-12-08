"""Throwaway P5 diagnostic: why do LightGBM fusion models report optimizer_steps=1?"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

print("lightgbm:", lgb.__version__)

feats = np.load("outputs/feature_cache/forensic_validation_r256_b111.npz", allow_pickle=True)
X = feats["features"]
meta = pd.read_parquet("outputs/feature_cache/forensic_validation_r256_b111_meta.parquet")
y = meta["label_a"].to_numpy()
print("X:", X.shape, "labels:", np.bincount(y))

# 1. Reproduce the EXACT run_fusion_cv path on a small slice
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "src")
from src.training.model_training import run_fusion_cv

sub = slice(0, 1200)
Xs = np.ascontiguousarray(X[sub], dtype=np.float32)
ys = y[sub]
res = run_fusion_cv(Xs, ys, n_splits=3, seed=42, model_type="lgb")
b = res["booster"]
print("run_fusion_cv booster: num_trees() =", b.num_trees(),
      "current_iteration() =", b.current_iteration(),
      "num_iterations attr =", getattr(b, "num_iterations", None))
print("best_iteration:", res.get("best_iteration"))
print("booster params (num_iterations-related):",
      {k: v for k, v in (b.params or {}).items() if "iter" in str(k) or "boost" in str(k)})

# 2. Control: same data via lgb.train directly (same params as run_fusion_cv)
params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1,
    "seed": 42,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
}
dtrain = lgb.Dataset(Xs, label=ys)
b2 = lgb.train(params, dtrain, num_boost_round=100)
print("direct lgb.train: num_trees() =", b2.num_trees(),
      "current_iteration() =", b2.current_iteration(),
      "num_iterations attr =", getattr(b2, "num_iterations", None))