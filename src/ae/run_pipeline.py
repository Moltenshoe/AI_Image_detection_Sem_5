"""End-to-End Class-Specific Convolutional Autoencoder & Hybrid AE v2 Runner.

Supports three selectable experiment modes:
- pixel:   Experiment 1 — Pixel-only baseline (Real Pixel AE + AI Pixel AE)
- feature: Experiment 2 — Feature-only baseline (Frozen MobileNetV3 + Real/AI Feature AE)
- hybrid:  Experiment 3 — Hybrid (Pixel + Feature + Validation-Calibrated Fusion)

Experimental Integrity:
    The validation split (9,000 samples) is partitioned into THREE strictly
    disjoint stratified sets using `split_validation_three_way`:
        1. ae_val:        AE early stopping / best-checkpoint selection ONLY.
        2. fusion_cal:    Fusion classifier & scaler fitting ONLY.
        3. threshold_sel: Untouched partition for final threshold selection ONLY.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, Literal, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from .dataset import AEDictAdapter
from .evaluation import (
    build_ablation_summary,
    evaluate_with_frozen_threshold,
    save_evaluation_plots,
    save_score_table,
    save_selected_residual_visualizations,
    select_validation_threshold,
)
from .feature_dataset import (
    InMemoryFeatureDataset,
    extract_features_from_dataset,
)
from .feature_extractor import FeatureExtractorConfig, MobileNetV3FeatureExtractor
from .feature_model import FeatureAEConfig, FeatureAutoencoder
from .feature_trainer import (
    FeatureAETrainer,
    FeatureTrainConfig,
    load_feature_ae_from_checkpoint,
)
from .fusion import (
    FusionClassifier,
    split_validation_three_way,
)
from .inference import (
    DualAEInference,
    FeatureDualAEInference,
    HybridAEInference,
    HybridDetectorBundle,
)
from .model import CAEConfig, ConvolutionalAutoencoder
from .trainer import AETrainConfig, AETrainer, load_ae_from_checkpoint, resolve_device, set_seed


def _get_validation_partitions(seed: int = 42) -> Dict[str, tuple[int, ...]]:
    """Build 3-way disjoint stratified validation partitions without decoding images."""
    val_ds = AEDictAdapter(split="validation", class_filter=None)
    labels = [e.label_a for e in val_ds._all_entries]
    sample_idxs = [e.sample_idx for e in val_ds._all_entries]
    return split_validation_three_way(labels=labels, sample_idxs=sample_idxs, seed=seed)


def run_ae_pipeline(
    output_dir: str = "outputs/ae",
    model_config: Optional[CAEConfig] = None,
    train_config: Optional[AETrainConfig] = None,
    num_workers: int = 2,
    threshold_criterion: str = "balanced_accuracy",
    epsilon: float = 1e-8,
    max_visualizations_per_class: int = 4,
    val_partitions: Optional[Dict[str, tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Experiment 1: Execute pixel-only baseline with disjoint validation partitions."""
    os.makedirs(output_dir, exist_ok=True)
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    plots_dir = os.path.join(output_dir, "plots")
    vis_dir = os.path.join(output_dir, "visualizations")

    m_cfg = model_config if model_config is not None else CAEConfig()
    t_cfg = train_config if train_config is not None else AETrainConfig()
    set_seed(t_cfg.seed)

    parts = val_partitions if val_partitions is not None else _get_validation_partitions(t_cfg.seed)

    with open(os.path.join(output_dir, "model_config.json"), "w") as f:
        json.dump(m_cfg.to_dict(), f, indent=2)
    with open(os.path.join(output_dir, "train_config.json"), "w") as f:
        json.dump(t_cfg.to_dict(), f, indent=2)

    real_train_ds = AEDictAdapter(split="train", class_filter="real")
    real_val_ds = AEDictAdapter(
        split="validation", class_filter="real", allowed_sample_idxs=parts["ae_val"]
    )
    ai_train_ds = AEDictAdapter(split="train", class_filter="ai")
    ai_val_ds = AEDictAdapter(
        split="validation", class_filter="ai", allowed_sample_idxs=parts["ae_val"]
    )

    pin = resolve_device(t_cfg.device).type == "cuda"
    real_train_loader = DataLoader(
        real_train_ds, batch_size=t_cfg.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin,
    )
    real_val_loader = DataLoader(
        real_val_ds, batch_size=t_cfg.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    ai_train_loader = DataLoader(
        ai_train_ds, batch_size=t_cfg.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin,
    )
    ai_val_loader = DataLoader(
        ai_val_ds, batch_size=t_cfg.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )

    real_ae = ConvolutionalAutoencoder(m_cfg)
    real_trainer = AETrainer(
        model=real_ae, target_class="real",
        train_config=t_cfg, checkpoint_dir=ckpt_dir,
    )
    real_summary = real_trainer.fit(real_train_loader, real_val_loader)

    ai_ae = ConvolutionalAutoencoder(m_cfg)
    ai_trainer = AETrainer(
        model=ai_ae, target_class="ai",
        train_config=t_cfg, checkpoint_dir=ckpt_dir,
    )
    ai_summary = ai_trainer.fit(ai_train_loader, ai_val_loader)

    best_real_ae, _ = load_ae_from_checkpoint(
        real_summary["best_checkpoint_path"], device=t_cfg.device
    )
    best_ai_ae, _ = load_ae_from_checkpoint(
        ai_summary["best_checkpoint_path"], device=t_cfg.device
    )

    infer = DualAEInference(
        real_ae=best_real_ae, ai_ae=best_ai_ae,
        device=t_cfg.device, epsilon=epsilon, use_amp=t_cfg.use_amp,
    )

    # Untouched threshold-selection validation partition
    val_thr_ds = AEDictAdapter(
        split="validation", class_filter=None, allowed_sample_idxs=parts["threshold_sel"]
    )
    val_thr_loader = DataLoader(
        val_thr_ds, batch_size=t_cfg.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    val_raw_df = infer.score_loader(val_thr_loader, default_split="validation")
    threshold_info = select_validation_threshold(val_raw_df, criterion=threshold_criterion)
    frozen_threshold = threshold_info["threshold"]

    with open(os.path.join(output_dir, "validation_threshold.json"), "w") as f:
        json.dump(threshold_info, f, indent=2)

    val_eval = evaluate_with_frozen_threshold(val_raw_df, frozen_threshold)
    save_score_table(val_eval["scored_df"], os.path.join(output_dir, "val_scores.csv"))
    save_evaluation_plots(val_eval["scored_df"], plots_dir, prefix="val")

    test_shared_ds = AEDictAdapter(split="test", class_filter=None)
    test_shared_loader = DataLoader(
        test_shared_ds, batch_size=t_cfg.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    t0 = time.perf_counter()
    if infer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(infer.device)
    test_raw_df = infer.score_loader(test_shared_loader, default_split="test")
    if infer.device.type == "cuda":
        torch.cuda.synchronize(infer.device)
    elapsed = time.perf_counter() - t0
    pixel_perf = {
        "num_samples": len(test_raw_df),
        "total_seconds": float(elapsed),
        "seconds_per_image": float(elapsed / max(len(test_raw_df), 1)),
        "peak_gpu_mb": float(
            torch.cuda.max_memory_allocated(infer.device) / (1024 ** 2)
            if infer.device.type == "cuda"
            else 0.0
        ),
    }

    test_eval = evaluate_with_frozen_threshold(test_raw_df, frozen_threshold)
    save_score_table(test_eval["scored_df"], os.path.join(output_dir, "test_scores.csv"))
    save_evaluation_plots(test_eval["scored_df"], plots_dir, prefix="test")

    save_selected_residual_visualizations(
        best_real_ae, best_ai_ae, test_shared_loader,
        out_dir=vis_dir, max_per_class=max_visualizations_per_class,
        device=t_cfg.device,
    )

    summary = {
        "mode": "pixel",
        "real_training": {k: v for k, v in real_summary.items() if k != "history"},
        "ai_training": {k: v for k, v in ai_summary.items() if k != "history"},
        "validation_threshold": threshold_info,
        "validation_metrics": val_eval["metrics"],
        "test_metrics": test_eval["metrics"],
        "test_performance": pixel_perf,
    }
    with open(os.path.join(output_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _build_feature_subset_view(
    full_ds: InMemoryFeatureDataset,
    class_filter: Optional[Union[str, int]] = None,
    allowed_sample_idxs: Optional[Sequence[int]] = None,
) -> InMemoryFeatureDataset:
    return InMemoryFeatureDataset(
        features=full_ds.features,
        labels=full_ds.labels,
        sample_idxs=full_ds.sample_idxs,
        image_ids=full_ds.image_ids,
        split=full_ds.split,
        preprocessing_version=full_ds.preprocessing_version,
        backbone_name=full_ds.backbone_name,
        weights_id=full_ds.weights_id,
        feature_dim=full_ds.feature_dim,
        preprocessing_config=full_ds.preprocessing_config,
        extractor_version=full_ds.extractor_version,
        l2_normalize=full_ds.l2_normalize,
        class_filter=class_filter,
        allowed_sample_idxs=allowed_sample_idxs,
    )


def run_feature_ae_pipeline(
    output_dir: str = "outputs/ae_feature",
    backbone_name: Literal["mobilenet_v3_large", "mobilenet_v3_small"] = "mobilenet_v3_large",
    extractor_config: Optional[FeatureExtractorConfig] = None,
    feature_model_config: Optional[FeatureAEConfig] = None,
    feature_train_config: Optional[FeatureTrainConfig] = None,
    feature_cache_dir: Optional[str] = "outputs/ae_feature_cache",
    num_workers: int = 2,
    threshold_criterion: str = "balanced_accuracy",
    epsilon: float = 1e-8,
    val_partitions: Optional[Dict[str, tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Experiment 2: Execute MobileNetV3 feature-only baseline independently."""
    os.makedirs(output_dir, exist_ok=True)
    ckpt_dir = os.path.join(output_dir, "checkpoints")

    ft_cfg = feature_train_config if feature_train_config is not None else FeatureTrainConfig()
    set_seed(ft_cfg.seed)
    parts = val_partitions if val_partitions is not None else _get_validation_partitions(ft_cfg.seed)

    ext_cfg = (
        extractor_config
        if extractor_config is not None
        else FeatureExtractorConfig(backbone_name=backbone_name)
    )
    extractor = MobileNetV3FeatureExtractor(
        backbone_name=ext_cfg.backbone_name,
        config=ext_cfg,
        device=ft_cfg.device,
    )
    fm_cfg = (
        feature_model_config
        if feature_model_config is not None
        else FeatureAEConfig(input_dim=extractor.feature_dim)
    )

    def _cache_path(split: str) -> Optional[str]:
        if feature_cache_dir is None:
            return None
        return os.path.join(
            feature_cache_dir,
            f"{split}_{extractor.config.backbone_name}_{extractor.config.extractor_version}.pt",
        )

    train_full = extract_features_from_dataset(
        AEDictAdapter(split="train", class_filter=None),
        extractor=extractor,
        batch_size=32,
        num_workers=num_workers,
        cache_path=_cache_path("train"),
    )
    val_full = extract_features_from_dataset(
        AEDictAdapter(split="validation", class_filter=None),
        extractor=extractor,
        batch_size=32,
        num_workers=num_workers,
        cache_path=_cache_path("validation"),
    )

    real_train = _build_feature_subset_view(train_full, class_filter="real")
    ai_train = _build_feature_subset_view(train_full, class_filter="ai")
    real_val = _build_feature_subset_view(
        val_full, class_filter="real", allowed_sample_idxs=parts["ae_val"]
    )
    ai_val = _build_feature_subset_view(
        val_full, class_filter="ai", allowed_sample_idxs=parts["ae_val"]
    )

    real_trainer = FeatureAETrainer(
        FeatureAutoencoder(fm_cfg), target_class="real", train_config=ft_cfg,
        checkpoint_dir=ckpt_dir, extractor_config=extractor.config,
    )
    real_summary = real_trainer.fit(
        DataLoader(real_train, batch_size=ft_cfg.batch_size, shuffle=True),
        DataLoader(real_val, batch_size=ft_cfg.batch_size, shuffle=False),
    )

    ai_trainer = FeatureAETrainer(
        FeatureAutoencoder(fm_cfg), target_class="ai", train_config=ft_cfg,
        checkpoint_dir=ckpt_dir, extractor_config=extractor.config,
    )
    ai_summary = ai_trainer.fit(
        DataLoader(ai_train, batch_size=ft_cfg.batch_size, shuffle=True),
        DataLoader(ai_val, batch_size=ft_cfg.batch_size, shuffle=False),
    )

    best_real_fae, _ = load_feature_ae_from_checkpoint(
        real_summary["best_checkpoint_path"], device=ft_cfg.device
    )
    best_ai_fae, _ = load_feature_ae_from_checkpoint(
        ai_summary["best_checkpoint_path"], device=ft_cfg.device
    )

    infer = FeatureDualAEInference(
        real_feature_ae=best_real_fae, ai_feature_ae=best_ai_fae,
        extractor=extractor, device=ft_cfg.device, epsilon=epsilon,
    )

    val_thr_view = _build_feature_subset_view(
        val_full, class_filter=None, allowed_sample_idxs=parts["threshold_sel"]
    )
    val_df, _ = infer.score_loader(
        DataLoader(val_thr_view, batch_size=ft_cfg.batch_size, shuffle=False),
        default_split="validation",
    )
    thr_info = select_validation_threshold(
        val_df, criterion=threshold_criterion, score_col="score_feature"
    )

    test_full = extract_features_from_dataset(
        AEDictAdapter(split="test", class_filter=None),
        extractor=extractor,
        batch_size=32,
        num_workers=num_workers,
        cache_path=_cache_path("test"),
    )
    test_df, test_perf = infer.score_loader(
        DataLoader(test_full, batch_size=ft_cfg.batch_size, shuffle=False),
        default_split="test",
    )
    test_eval = evaluate_with_frozen_threshold(
        test_df, thr_info["threshold"], score_col="score_feature"
    )

    summary = {
        "mode": "feature",
        "backbone_name": extractor.config.backbone_name,
        "feature_dim": extractor.feature_dim,
        "real_training": {k: v for k, v in real_summary.items() if k != "history"},
        "ai_training": {k: v for k, v in ai_summary.items() if k != "history"},
        "validation_threshold": thr_info,
        "test_metrics": test_eval["metrics"],
        "test_performance": test_perf,
    }
    with open(os.path.join(output_dir, "feature_evaluation_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_hybrid_ae_pipeline(
    output_dir: str = "outputs/ae_hybrid",
    backbone_name: Literal["mobilenet_v3_large", "mobilenet_v3_small"] = "mobilenet_v3_large",
    extractor_config: Optional[FeatureExtractorConfig] = None,
    pixel_train_config: Optional[AETrainConfig] = None,
    feature_train_config: Optional[FeatureTrainConfig] = None,
    feature_cache_dir: Optional[str] = "outputs/ae_feature_cache",
    fusion_model_type: Literal["logistic", "mlp"] = "logistic",
    num_workers: int = 2,
    threshold_criterion: str = "balanced_accuracy",
    epsilon: float = 1e-8,
) -> Dict[str, Any]:
    """Experiment 3: Run Pixel-only, Feature-only, and Hybrid Fusion with 3-way val split."""
    os.makedirs(output_dir, exist_ok=True)
    p_cfg = pixel_train_config if pixel_train_config is not None else AETrainConfig()
    f_cfg = feature_train_config if feature_train_config is not None else FeatureTrainConfig()
    ext_cfg = (
        extractor_config
        if extractor_config is not None
        else FeatureExtractorConfig(backbone_name=backbone_name)
    )

    val_parts = _get_validation_partitions(seed=p_cfg.seed)

    pix_out = os.path.join(output_dir, "pixel_baseline")
    feat_out = os.path.join(output_dir, "feature_baseline")

    pix_summary = run_ae_pipeline(
        output_dir=pix_out, train_config=p_cfg, num_workers=num_workers,
        threshold_criterion=threshold_criterion, epsilon=epsilon,
        val_partitions=val_parts,
    )
    feat_summary = run_feature_ae_pipeline(
        output_dir=feat_out, backbone_name=backbone_name, extractor_config=ext_cfg,
        feature_train_config=f_cfg, feature_cache_dir=feature_cache_dir,
        num_workers=num_workers, threshold_criterion=threshold_criterion,
        epsilon=epsilon, val_partitions=val_parts,
    )

    real_pixel_ae, _ = load_ae_from_checkpoint(
        pix_summary["real_training"]["best_checkpoint_path"], device=p_cfg.device
    )
    ai_pixel_ae, _ = load_ae_from_checkpoint(
        pix_summary["ai_training"]["best_checkpoint_path"], device=p_cfg.device
    )
    real_feat_ae, _ = load_feature_ae_from_checkpoint(
        feat_summary["real_training"]["best_checkpoint_path"], device=f_cfg.device
    )
    ai_feat_ae, _ = load_feature_ae_from_checkpoint(
        feat_summary["ai_training"]["best_checkpoint_path"], device=f_cfg.device
    )
    extractor = MobileNetV3FeatureExtractor(
        backbone_name=ext_cfg.backbone_name, config=ext_cfg, device=p_cfg.device
    )

    hybrid_infer = HybridAEInference(
        real_pixel_ae=real_pixel_ae, ai_pixel_ae=ai_pixel_ae,
        real_feature_ae=real_feat_ae, ai_feature_ae=ai_feat_ae,
        extractor=extractor, device=p_cfg.device, epsilon=epsilon, use_amp=p_cfg.use_amp,
    )

    cal_loader = DataLoader(
        AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=val_parts["fusion_cal"]),
        batch_size=p_cfg.batch_size, shuffle=False, num_workers=num_workers,
    )
    thr_loader = DataLoader(
        AEDictAdapter(split="validation", class_filter=None, allowed_sample_idxs=val_parts["threshold_sel"]),
        batch_size=p_cfg.batch_size, shuffle=False, num_workers=num_workers,
    )
    test_loader = DataLoader(
        AEDictAdapter(split="test", class_filter=None),
        batch_size=p_cfg.batch_size, shuffle=False, num_workers=num_workers,
    )

    cal_df, _ = hybrid_infer.score_loader(cal_loader, default_split="validation")
    thr_df, _ = hybrid_infer.score_loader(thr_loader, default_split="validation")
    test_df, hybrid_perf = hybrid_infer.score_loader(test_loader, default_split="test")

    fusion_ablations: Dict[str, Any] = {}
    for subset_name in ("all_6", "log_errors_4", "scores_2"):
        fusion = FusionClassifier(
            model_type=fusion_model_type, feature_subset=subset_name,
            epsilon=epsilon, seed=p_cfg.seed,
        )
        fusion.fit(cal_df)
        if subset_name == "all_6":
            fusion.save(os.path.join(output_dir, "fusion_classifier.pkl"))
            bundle_thr_sub = thr_df.copy()
            bundle_thr_sub["score_hybrid"] = fusion.predict_proba(bundle_thr_sub)
            bundle_thr_info = select_validation_threshold(
                bundle_thr_sub, criterion=threshold_criterion, score_col="score_hybrid"
            )
            bundle = HybridDetectorBundle(
                real_pixel_ae=real_pixel_ae,
                ai_pixel_ae=ai_pixel_ae,
                real_feature_ae=real_feat_ae,
                ai_feature_ae=ai_feat_ae,
                extractor=extractor,
                fusion_classifier=fusion,
                threshold=bundle_thr_info["threshold"],
                epsilon=epsilon,
                metadata={
                    "validation_partition_sizes": {k: len(v) for k, v in val_parts.items()},
                    "seed": p_cfg.seed,
                },
            )
            bundle.save(os.path.join(output_dir, "hybrid_detector_bundle.pt"))

        thr_sub = thr_df.copy()
        thr_sub["score_hybrid"] = fusion.predict_proba(thr_sub)
        thr_info = select_validation_threshold(
            thr_sub, criterion=threshold_criterion, score_col="score_hybrid"
        )

        test_sub = test_df.copy()
        test_sub["score_hybrid"] = fusion.predict_proba(test_sub)
        eval_out = evaluate_with_frozen_threshold(
            test_sub, thr_info["threshold"], score_col="score_hybrid"
        )
        fusion_ablations[subset_name] = {
            "validation_threshold": thr_info,
            "test_metrics": eval_out["metrics"],
        }

    ablation = build_ablation_summary(
        pixel_metrics=pix_summary["test_metrics"],
        feature_metrics=feat_summary["test_metrics"],
        hybrid_metrics=fusion_ablations["all_6"]["test_metrics"],
        pixel_perf=pix_summary["test_performance"],
        feature_perf=feat_summary["test_performance"],
        hybrid_perf=hybrid_perf,
    )
    summary = {
        "mode": "hybrid",
        "backbone_name": extractor.config.backbone_name,
        "feature_dim": extractor.feature_dim,
        "validation_partition_sizes": {k: len(v) for k, v in val_parts.items()},
        "fusion_ablations": fusion_ablations,
        "hybrid_test_performance": hybrid_perf,
        "ablation": ablation,
    }
    with open(os.path.join(output_dir, "hybrid_ablation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Class-Specific CAE / Hybrid AE v2 Pipeline")
    parser.add_argument("--mode", choices=["pixel", "feature", "hybrid"], default="pixel")
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v3_large", "mobilenet_v3_small"],
        default="mobilenet_v3_large",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/ae")
    parser.add_argument("--feature-cache-dir", type=str, default="outputs/ae_feature_cache")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fusion-model", choices=["logistic", "mlp"], default="logistic")
    args = parser.parse_args()

    p_cfg = AETrainConfig(
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.lr,
        seed=args.seed,
        device=args.device,
    )
    f_cfg = FeatureTrainConfig(
        batch_size=args.feature_batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.lr,
        seed=args.seed,
        device=args.device,
    )

    if args.mode == "pixel":
        run_ae_pipeline(output_dir=args.output_dir, train_config=p_cfg, num_workers=args.num_workers)
    elif args.mode == "feature":
        run_feature_ae_pipeline(
            output_dir=args.output_dir,
            backbone_name=args.backbone,
            feature_train_config=f_cfg,
            feature_cache_dir=args.feature_cache_dir,
            num_workers=args.num_workers,
        )
    else:
        run_hybrid_ae_pipeline(
            output_dir=args.output_dir,
            backbone_name=args.backbone,
            pixel_train_config=p_cfg,
            feature_train_config=f_cfg,
            feature_cache_dir=args.feature_cache_dir,
            fusion_model_type=args.fusion_model,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
