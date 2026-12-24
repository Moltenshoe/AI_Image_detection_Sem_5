"""Deterministic generator-stratified splits of the VERIFIED 42,000-row training parquet.

Internal Train (80%) / Internal Val + Hold-out Test (20%), stratified by generator. The split
is a pure function of (seed, image_id set): identical for both arms.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.model_selection import train_test_split

import logo_common as C

TRAIN_FRAC = 0.80


def build(data: Dict[str, Any], seed: int = C.SEED) -> Dict[str, Any]:
    strat = data["meta"]["generator_name"].astype(str).to_numpy()
    n = len(data["y"])
    idx = np.arange(n)
    itr, iva = train_test_split(idx, test_size=1.0 - TRAIN_FRAC, random_state=seed, stratify=strat)
    itr, iva = np.sort(itr), np.sort(iva)
    split = {"internal_train": itr, "internal_val": iva}
    sd = {
        "source": "data/forensic_dataset/features.parquet (verified: historical checkpoint AUC 0.996, "
                  "20/20 re-extracted rows bit-identical)",
        "rows_total": int(n), "seed": seed, "stratified_by": "generator_name",
        "internal_train_fraction": TRAIN_FRAC,
        "internal_train": {**C.count_by(strat[itr]), "rows": int(len(itr)),
                           "identity_hash": C.sha256_bytes(itr, data["meta"]["image_id"].astype(str).to_numpy()[itr])},
        "internal_val": {**C.count_by(strat[iva]), "rows": int(len(iva)),
                         "identity_hash": C.sha256_bytes(iva, data["meta"]["image_id"].astype(str).to_numpy()[iva])},
        "overlap_internal_train_val": int(len(np.intersect1d(itr, iva))),
        "rows": {k: v for k, v in split.items()},
    }
    return sd


def arm_view(data: Dict[str, Any], sd: Dict[str, Any], held_out: bool) -> Dict[str, Any]:
    """Apply the arm's exclusion rule to internal train (and to the threshold slice of internal val)."""
    itr, iva = sd["rows"]["internal_train"], sd["rows"]["internal_val"]
    gen = data["meta"]["generator_name"].astype(str).to_numpy()
    keep_tr = itr if not held_out else itr[gen[itr] != C.HELD_OUT]
    keep_va = iva if not held_out else iva[gen[iva] != C.HELD_OUT]
    thr = C.threshold_slice(keep_va, gen[keep_va], seed=sd["seed"])
    return {"train_idx": keep_tr, "val_idx": keep_va, "thr_pos": thr,
            "removed_train": int(len(itr) - len(keep_tr)), "removed_val": int(len(iva) - len(keep_va)),
            "train_generators": C.count_by(gen[keep_tr]), "val_generators": C.count_by(gen[keep_va]),
            "thr_generators": C.count_by(gen[keep_va[thr]])}
