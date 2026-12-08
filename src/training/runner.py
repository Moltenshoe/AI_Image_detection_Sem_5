"""Phase 4 — Experiment Runner & CLI Entry Point.

Executes a single configured experiment or an explicit group from the
ExperimentRegistry, dispatching cleanly to:
- Forensic LightGBM / TinyMLP
- RGB MobileNetV3 / ShuffleNetV2
- Existing Hybrid AE v2 (`src.ae.run_pipeline`) preserving its 3-way validation split
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.data.split_dataset import create_dataloader
from src.experiments.config import ExperimentConfig
from src.experiments.registry import build_default_registry
from src.rgb.split_dataset import RGBSplitDataset

from .forensic_features import load_or_extract_forensic_split
from .models import TinyMLP, build_model
from .trainer import LightGBMTrainer, PyTorchTrainer


def run_experiment(
    config: ExperimentConfig,
    resume: bool = False,
    num_workers: int = 0,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    feature_cache_dir: Optional[str] = "outputs/feature_cache",
) -> Dict[str, Any]:
    """Run training + validation for a single ExperimentConfig (never touches test)."""
    os.makedirs(config.output_dir, exist_ok=True)
    config.save()

    if config.pipeline in ("ae", "hybrid"):
        # Preserve existing AE v2 pipeline & 3-way validation split untouched
        from src.ae.feature_trainer import FeatureTrainConfig
        from src.ae.run_pipeline import (
            run_ae_pipeline,
            run_feature_ae_pipeline,
            run_hybrid_ae_pipeline,
        )
        from src.ae.trainer import AETrainConfig

        ae_mode = config.feature_representation.get("ae_mode", "hybrid")
        backbone = config.feature_representation.get("backbone", "mobilenet_v3_large")
        fusion_subset = config.feature_representation.get("fusion_subset", "all_6")

        if ae_mode == "pixel":
            t_cfg = AETrainConfig(
                batch_size=config.batch_size,
                max_epochs=config.max_epochs,
                seed=config.seed,
                use_amp=config.use_amp,
            )
            return run_ae_pipeline(
                output_dir=config.output_dir,
                train_config=t_cfg,
                num_workers=num_workers,
            )
        elif ae_mode == "feature":
            f_cfg = FeatureTrainConfig(
                batch_size=config.batch_size,
                max_epochs=config.max_epochs,
                seed=config.seed,
                use_amp=config.use_amp,
            )
            return run_feature_ae_pipeline(
                output_dir=config.output_dir,
                backbone_name=backbone,
                train_config=f_cfg,
                num_workers=num_workers,
            )
        else:
            p_cfg = AETrainConfig(
                batch_size=config.batch_size,
                max_epochs=config.max_epochs,
                seed=config.seed,
                use_amp=config.use_amp,
            )
            f_cfg = FeatureTrainConfig(
                batch_size=64,
                max_epochs=config.max_epochs,
                seed=config.seed,
                use_amp=config.use_amp,
            )
            return run_hybrid_ae_pipeline(
                output_dir=config.output_dir,
                backbone_name=backbone,
                pixel_train_config=p_cfg,
                feature_train_config=f_cfg,
                num_workers=num_workers,
            )

    if config.pipeline == "forensic":
        X_tr, y_tr, _, feat_names = load_or_extract_forensic_split(
            "train", config, cache_dir=feature_cache_dir, max_samples=max_train_samples
        )
        X_va, y_va, _, _ = load_or_extract_forensic_split(
            "validation", config, cache_dir=feature_cache_dir, max_samples=max_val_samples
        )
        model = build_model(config, input_dim=len(feat_names))
        extra_meta = {"feature_names": feat_names}

        if config.model_architecture == "lightgbm":
            trainer = LightGBMTrainer(model, config, extra_metadata=extra_meta)
            return trainer.fit(X_tr, y_tr, X_va, y_va)

        if isinstance(model, TinyMLP):
            mean = X_tr.mean(axis=0)
            std = X_tr.std(axis=0)
            model.set_normalization(mean, std)

        tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        va_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))
        tr_loader = create_dataloader(
            tr_ds, batch_size=config.batch_size, shuffle=True, num_workers=0, seed=config.seed
        )
        va_loader = create_dataloader(
            va_ds, batch_size=config.batch_size, shuffle=False, num_workers=0, seed=config.seed
        )
        pt_trainer = PyTorchTrainer(model, config, extra_metadata=extra_meta)
        return pt_trainer.fit(tr_loader, va_loader, resume=resume)

    if config.pipeline == "rgb":
        from src.rgb.input_contract import resolve_input_kind
        from src.rgb.pid_cache import configured_pid_cache

        input_kind = resolve_input_kind(config.feature_representation)
        tr_ds = RGBSplitDataset(
            split="train",
            input_kind=input_kind,
            pid_cache=configured_pid_cache(config.resolution, "train") if input_kind == "rgb_pid" else None,
            resolution=config.resolution,
            train_fraction=config.train_fraction,
            subset_seed=config.seed,
            return_metadata=False,
        )
        va_ds = RGBSplitDataset(
            split="validation",
            input_kind=input_kind,
            pid_cache=configured_pid_cache(config.resolution, "validation") if input_kind == "rgb_pid" else None,
            resolution=config.resolution,
            train_fraction=1.0,
            return_metadata=False,
        )
        if max_train_samples is not None:
            tr_ds = torch.utils.data.Subset(tr_ds, list(range(min(len(tr_ds), max_train_samples))))  # type: ignore[assignment]
        if max_val_samples is not None:
            va_ds = torch.utils.data.Subset(va_ds, list(range(min(len(va_ds), max_val_samples))))  # type: ignore[assignment]

        tr_loader = create_dataloader(
            tr_ds, batch_size=config.batch_size, shuffle=True, num_workers=num_workers, seed=config.seed
        )
        va_loader = create_dataloader(
            va_ds, batch_size=config.batch_size, shuffle=False, num_workers=num_workers, seed=config.seed
        )
        model = build_model(config)
        pt_trainer = PyTorchTrainer(model, config, extra_metadata={"rgb_input": input_kind})
        return pt_trainer.fit(tr_loader, va_loader, resume=resume)

    raise ValueError(f"Unsupported pipeline: {config.pipeline!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run configured AI-image detection experiment(s).")
    parser.add_argument("--experiment-id", type=str, default=None, help="Single registered experiment ID.")
    parser.add_argument("--group", type=str, default=None, help="Run all experiments in a registry group.")
    parser.add_argument("--config-path", type=str, default=None, help="Path to a standalone config.json.")
    parser.add_argument("--list", action="store_true", help="List all registered experiments and exit.")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pt if present.")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    reg = build_default_registry()
    if args.list:
        for exp_id in reg.list_ids():
            cfg = reg.get(exp_id)
            print(f"{exp_id}  [{cfg.pipeline} | {cfg.group} | r={cfg.resolution} | frac={cfg.train_fraction}]")
        return

    configs: List[ExperimentConfig] = []
    if args.config_path is not None:
        configs.append(ExperimentConfig.load(args.config_path))
    elif args.experiment_id is not None:
        configs.append(reg.get(args.experiment_id))
    elif args.group is not None:
        configs.extend(reg.filter(group=args.group))
        if not configs:
            raise ValueError(f"No experiments found in group '{args.group}'.")
    else:
        parser.error("Provide --experiment-id, --group, --config-path, or --list.")

    results = []
    for cfg in configs:
        print(f"=== Running training: {cfg.experiment_id} ===")
        res = run_experiment(cfg, resume=args.resume, num_workers=args.num_workers)
        results.append(res)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
