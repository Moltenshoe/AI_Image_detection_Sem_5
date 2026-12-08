"""Phase 5 — Block 4 Model Evaluator (Validation & Frozen-Threshold Test)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.split_dataset import create_dataloader
from src.data.deduplicated_manifest import retained_sample_idxs, expected_retained_count
from src.experiments.config import ExperimentConfig, validate_checkpoint_compatibility
from src.rgb.split_dataset import RGBSplitDataset
from src.rgb.input_contract import resolve_input_kind
from src.rgb.pid_cache import configured_pid_cache
from src.training.forensic_features import load_or_extract_forensic_split
from src.training.models import LightGBMClassifierWrapper, build_model
from src.training.trainer import resolve_device

from .analysis import (
    analyze_by_generator,
    analyze_errors,
    analyze_real_vs_ai,
    measure_model_efficiency,
)
from .metrics import compute_binary_metrics
from .validation_results import build_validation_results
from .robustness import evaluate_compression_robustness
from .visualizations import (
    plot_confusion_matrix,
    plot_per_generator_performance,
    plot_pr_curve,
    plot_roc_curve,
    plot_score_distribution,
    plot_training_curves,
)


class ModelEvaluator:
    """Loads a trained experiment checkpoint and evaluates on validation or test."""

    def __init__(
        self,
        experiment_dir: str,
        checkpoint_name: str = "best_checkpoint.pt",
        device: str = "auto",
    ) -> None:
        self.experiment_dir = os.path.abspath(experiment_dir)
        self.config_path = os.path.join(self.experiment_dir, "config.json")
        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(f"Experiment config not found: {self.config_path}")
        self.config = ExperimentConfig.load(self.config_path)

        self.checkpoint_path = os.path.join(self.config.checkpoint_dir, checkpoint_name)
        if not os.path.isfile(self.checkpoint_path):
            alt_path = os.path.join(self.experiment_dir, "checkpoints", checkpoint_name)
            if os.path.isfile(alt_path):
                self.checkpoint_path = alt_path
            else:
                raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = resolve_device(device)
        self.plots_dir = os.path.join(self.experiment_dir, "plots")
        os.makedirs(self.plots_dir, exist_ok=True)

        self.ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        validate_checkpoint_compatibility(self.ckpt, self.config)
        self.extra_metadata = dict(self.ckpt.get("extra_metadata", {}))
        self.model = self._restore_model()

    def _restore_model(self) -> Any:
        if "model_wrapper" in self.ckpt:
            return self.ckpt["model_wrapper"]

        feat_names = self.extra_metadata.get("feature_names")
        input_dim = len(feat_names) if feat_names is not None else None
        if input_dim is None and "model_state_dict" in self.ckpt:
            sd = self.ckpt["model_state_dict"]
            if "feature_mean" in sd:
                input_dim = int(sd["feature_mean"].numel())
        model = build_model(self.config, input_dim=input_dim)
        model.load_state_dict(self.ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model

    def _predict_split(
        self,
        split: str,
        max_samples: Optional[int] = None,
        num_workers: int = 0,
        feature_cache_dir: Optional[str] = "outputs/feature_cache",
    ) -> Tuple[pd.DataFrame, Optional[int]]:
        if self.config.pipeline == "forensic":
            pca_meta = self.extra_metadata.get("pca_transform")
            if pca_meta is not None:
                from src.training.feature_pca import (
                    PCAFitSpec,
                    PCATransformer,
                    load_transformed_split,
                    save_transformed_split,
                )

                source_names = list(
                    self.extra_metadata.get("source_feature_names")
                    or pca_meta["spec"]["feature_names"]
                )
                eval_cfg = ExperimentConfig.from_dict(self.config.to_dict())
                eval_cfg.feature_representation = {"feature_names": source_names}
                X_raw, y, meta_df, _ = load_or_extract_forensic_split(
                    split=split,
                    config=eval_cfg,
                    cache_dir=feature_cache_dir,
                    max_samples=max_samples,
                )
                spec = PCAFitSpec(**pca_meta["spec"])
                transformer = PCATransformer.load(feature_cache_dir, spec)
                sidx = meta_df["sample_idx"].to_numpy(dtype=np.int64)
                use_cache = feature_cache_dir is not None and max_samples is None
                cached = (
                    load_transformed_split(feature_cache_dir, spec, split, sidx)
                    if use_cache
                    else None
                )
                if cached is not None and np.array_equal(cached[1], np.asarray(y, dtype=np.int64)):
                    X = cached[0]
                else:
                    X = transformer.transform(X_raw)
                    if use_cache:
                        save_transformed_split(feature_cache_dir, spec, split, X, y, sidx)
                feat_names = transformer.component_names
            else:
                eval_cfg = self.config
                if self.extra_metadata.get("feature_names"):
                    eval_cfg = ExperimentConfig.from_dict(self.config.to_dict())
                    eval_cfg.feature_representation = {
                        "feature_names": list(self.extra_metadata["feature_names"])
                    }
                X, y, meta_df, feat_names = load_or_extract_forensic_split(
                    split=split,
                    config=eval_cfg,
                    cache_dir=feature_cache_dir,
                    max_samples=max_samples,
                )
            if not isinstance(self.model, nn.Module) and hasattr(self.model, "predict_proba"):
                scores = self.model.predict_proba(X)
            else:
                assert isinstance(self.model, nn.Module)
                self.model.eval()
                scores_list: List[np.ndarray] = []
                bs = max(64, self.config.batch_size)
                with torch.no_grad():
                    for start in range(0, len(X), bs):
                        xb = torch.from_numpy(X[start : start + bs]).to(self.device)
                        logits = self.model(xb)
                        probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                        scores_list.append(np.atleast_1d(probs))
                scores = np.concatenate(scores_list, axis=0) if scores_list else np.array([], dtype=np.float64)

            df = meta_df.copy()
            df["label_a"] = y
            df["score"] = scores.astype(np.float64)
            return df, len(feat_names)

        if self.config.pipeline == "rgb":
            input_kind = resolve_input_kind(self.config.feature_representation)
            # Persistent caches intentionally exclude test; test predictions use the
            # same approved on-the-fly PiD extractor without cache lookup.
            cache = (
                configured_pid_cache(self.config.resolution, split)
                if input_kind == "rgb_pid" and split in ("train", "validation")
                else None
            )
            ds = RGBSplitDataset(
                split=split,
                input_kind=input_kind,
                pid_cache=cache,
                resolution=self.config.resolution,
                train_fraction=1.0,
                return_metadata=True,
            )
            if max_samples is not None and len(ds) > max_samples:
                ds_eval: Any = torch.utils.data.Subset(ds, list(range(int(max_samples))))
            else:
                ds_eval = ds

            loader = create_dataloader(
                ds_eval,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=num_workers,
            )
            assert isinstance(self.model, nn.Module)
            self.model.eval()
            rows: List[Dict[str, Any]] = []
            with torch.inference_mode():
                for x_batch, y_batch, meta_batch in loader:
                    x_batch = x_batch.to(self.device, non_blocking=True)
                    probs = torch.sigmoid(self.model(x_batch)).squeeze(-1).cpu().numpy()
                    probs = np.atleast_1d(probs)
                    for i in range(len(probs)):
                        rows.append({
                            "sample_idx": int(meta_batch["sample_idx"][i]),
                            "image_id": str(meta_batch["image_id"][i]),
                            "label_a": int(y_batch[i]),
                            "label_b": int(meta_batch["label_b"][i]),
                            "generator_name": str(meta_batch["generator_name"][i]),
                            "split": split,
                            "score": float(probs[i]),
                        })
            return pd.DataFrame(rows), None

        raise ValueError(
            f"ModelEvaluator handles forensic and rgb pipelines; "
            f"AE v2 uses src/ae/evaluation.py (got '{self.config.pipeline}')."
        )

    def _generate_plots(
        self,
        df: pd.DataFrame,
        metrics: Dict[str, Any],
        gen_records: List[Dict[str, Any]],
        split: str,
    ) -> Dict[str, Optional[str]]:
        y_true = df["label_a"].to_numpy(dtype=np.int64)
        y_score = df["score"].to_numpy(dtype=np.float64)
        prefix = "val" if split == "validation" else "test"

        plots: Dict[str, Optional[str]] = {}
        history_path = os.path.join(self.experiment_dir, "training_history.json")
        if os.path.isfile(history_path):
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            plots["loss_curves"] = plot_training_curves(
                history, os.path.join(self.plots_dir, "loss_curves.png")
            )

        plots["roc_curve"] = plot_roc_curve(
            y_true, y_score, metrics["roc_auc"],
            os.path.join(self.plots_dir, f"{prefix}_roc_curve.png"),
            title=f"{self.config.experiment_id} ({split} ROC)",
        )
        plots["pr_curve"] = plot_pr_curve(
            y_true, y_score, metrics["pr_auc"],
            os.path.join(self.plots_dir, f"{prefix}_pr_curve.png"),
            title=f"{self.config.experiment_id} ({split} PR)",
        )
        plots["confusion_matrix"] = plot_confusion_matrix(
            metrics["confusion_matrix"]["matrix"],
            os.path.join(self.plots_dir, f"{prefix}_confusion_matrix.png"),
            title=f"{self.config.experiment_id} ({split} CM)",
        )
        plots["score_distribution"] = plot_score_distribution(
            y_true, y_score, metrics["threshold"],
            os.path.join(self.plots_dir, f"{prefix}_score_distribution.png"),
            title=f"{self.config.experiment_id} ({split} Scores)",
        )
        plots["per_generator"] = plot_per_generator_performance(
            gen_records,
            os.path.join(self.plots_dir, f"{prefix}_per_generator.png"),
            title=f"{self.config.experiment_id} ({split} Per-Generator)",
        )
        return plots

    def evaluate_validation(
        self,
        threshold_criterion: str = "balanced_accuracy",
        max_samples: Optional[int] = None,
        num_workers: int = 0,
        run_robustness: bool = False,
        robustness_max_samples: int = 200,
        feature_cache_dir: Optional[str] = "outputs/feature_cache",
        pred_df: Optional[pd.DataFrame] = None,
        threshold_sel_ids: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Evaluate on validation, freeze threshold on threshold_sel ONLY, write one
        self-consistent validation_results.json (schema v2).

        When `pred_df` (canonical prediction table) is supplied, no additional
        inference is performed — every metric derives from that table.
        """
        if pred_df is not None:
            df = pred_df.copy()
            if "score" not in df.columns and "raw_score" in df.columns:
                df["score"] = df["raw_score"]
            input_dim = (
                len(self.extra_metadata["feature_names"])
                if self.extra_metadata.get("feature_names")
                else None
            )
        else:
            df, input_dim = self._predict_split(
                "validation", max_samples=max_samples, num_workers=num_workers, feature_cache_dir=feature_cache_dir
            )

        if threshold_sel_ids is None and max_samples is None and len(df) == 9000:
            from src.fusion.late_fusion import get_fusion_validation_partitions

            threshold_sel_ids = get_fusion_validation_partitions(seed=int(self.config.seed))["threshold_sel"]

        results = build_validation_results(
            df,
            experiment_id=self.config.experiment_id,
            pipeline=self.config.pipeline,
            seed=int(self.config.seed),
            threshold_criterion=threshold_criterion,
            threshold_sel_ids=threshold_sel_ids,
        )
        metrics = results["metrics"]
        gen_records = results["per_generator"]
        efficiency = measure_model_efficiency(
            self.model, self.config, self.checkpoint_path, input_dim=input_dim, device=self.device
        )
        plots = self._generate_plots(df, metrics, gen_records, split="validation")

        robustness_res = None
        if run_robustness:
            robustness_res = evaluate_compression_robustness(
                self.model,
                self.config,
                frozen_threshold=float(results["frozen_threshold"]),
                split="validation",
                max_samples=robustness_max_samples,
                device=self.device,
            )

        results.update(
            {
                "feature_count": int(len(self.extra_metadata["feature_names"]))
                if "feature_names" in self.extra_metadata
                else None,
                "feature_names": self.extra_metadata.get("feature_names"),
                "validation_protocol": self.config.validation_protocol,
                "efficiency": efficiency,
                "robustness": robustness_res,
                "plots": plots,
            }
        )

        out_path = os.path.join(self.experiment_dir, "validation_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return results

    def evaluate_test(
        self,
        frozen_threshold: Optional[float] = None,
        max_samples: Optional[int] = None,
        num_workers: int = 0,
        run_robustness: bool = False,
        robustness_max_samples: int = 200,
        feature_cache_dir: Optional[str] = "outputs/feature_cache",
    ) -> Dict[str, Any]:
        """Evaluate on test split using ONLY a pre-frozen validation threshold."""
        if frozen_threshold is None:
            val_path = os.path.join(self.experiment_dir, "validation_results.json")
            if not os.path.isfile(val_path):
                raise ValueError(
                    "Cannot evaluate test split without a frozen validation threshold. "
                    "Run evaluate_validation() first or pass frozen_threshold explicitly."
                )
            with open(val_path, "r", encoding="utf-8") as f:
                val_data = json.load(f)
            frozen_threshold = float(val_data["frozen_threshold"])

        df, input_dim = self._predict_split(
            "test", max_samples=max_samples, num_workers=num_workers, feature_cache_dir=feature_cache_dir
        )
        y_true = df["label_a"].to_numpy(dtype=np.int64)
        y_score = df["score"].to_numpy(dtype=np.float64)

        metrics = compute_binary_metrics(y_true, y_score, threshold=frozen_threshold)
        real_vs_ai = analyze_real_vs_ai(df, frozen_threshold)
        gen_records = analyze_by_generator(df, frozen_threshold)
        errors = analyze_errors(df, frozen_threshold)
        efficiency = measure_model_efficiency(
            self.model, self.config, self.checkpoint_path, input_dim=input_dim, device=self.device
        )
        plots = self._generate_plots(df, metrics, gen_records, split="test")

        robustness_res = None
        if run_robustness:
            robustness_res = evaluate_compression_robustness(
                self.model,
                self.config,
                frozen_threshold=frozen_threshold,
                split="test",
                max_samples=robustness_max_samples,
                device=self.device,
            )

        results: Dict[str, Any] = {
            "experiment_id": self.config.experiment_id,
            "pipeline": self.config.pipeline,
            "feature_count": int(len(self.extra_metadata["feature_names"])) if "feature_names" in self.extra_metadata else None,
            "feature_names": self.extra_metadata.get("feature_names"),
            "split": "test",
            "validation_protocol": self.config.validation_protocol,
            "frozen_threshold": float(frozen_threshold),
            "metrics": metrics,
            "real_vs_ai": real_vs_ai,
            "per_generator": gen_records,
            "error_analysis": errors,
            "efficiency": efficiency,
            "robustness": robustness_res,
            "plots": plots,
        }

        out_path = os.path.join(self.experiment_dir, "test_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return results
