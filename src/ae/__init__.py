"""Block 2 — Autoencoder (AE) Data Interface.

Independent Block 2 module providing data loading infrastructure for two class-specific
Convolutional Autoencoders (CAEs):
- Real Autoencoder: Trained exclusively on real images (label_a == 0).
- AI Autoencoder: Trained exclusively on AI-generated images (label_a == 1).

Public API:
    Datasets:
        AEDataset: General-purpose AE dataset supporting class filtering and shared evaluation.
        RealAEDataset: Convenience dataset pre-configured for real images.
        AIAEDataset: Convenience dataset pre-configured for AI images.

    Loaders:
        create_ae_loader: General-purpose DataLoader factory.
        create_real_ae_loader: DataLoader factory for real images.
        create_ai_ae_loader: DataLoader factory for AI images.
        create_ae_eval_loader: Evaluation loader (shared or class-specific).
        create_real_ae_train_loader: Training loader for Real AE.
        create_real_ae_val_loader: Validation loader for Real AE.
        create_real_ae_test_loader: Test loader for Real AE.
        create_ai_ae_train_loader: Training loader for AI AE.
        create_ai_ae_val_loader: Validation loader for AI AE.
        create_ai_ae_test_loader: Test loader for AI AE.
"""

from __future__ import annotations

from .dataset import (
    AEDataset,
    AEDictAdapter,
    AIAEDataset,
    RealAEDataset,
)
from .benchmark import benchmark_backbone_and_hybrid, measure_macs_and_flops
from .evaluation import (
    build_ablation_summary,
    compute_class_error_stats,
    evaluate_by_generator,
    evaluate_with_frozen_threshold,
    save_evaluation_plots,
    save_score_table,
    save_selected_residual_visualizations,
    select_validation_threshold,
)
from .feature_dataset import (
    InMemoryFeatureDataset,
    extract_features_from_dataset,
    load_feature_cache,
    save_feature_cache,
)
from .feature_extractor import (
    EXTRACTOR_VERSION,
    SUPPORTED_BACKBONES,
    FeatureExtractorConfig,
    MobileNetV3FeatureExtractor,
)
from .feature_model import FeatureAEConfig, FeatureAutoencoder
from .feature_trainer import (
    FeatureAETrainer,
    FeatureTrainConfig,
    load_feature_ae_from_checkpoint,
)
from .fusion import (
    FUSION_FEATURE_COLUMNS,
    FusionClassifier,
    split_validation_for_fusion,
    split_validation_three_way,
    transform_fusion_features,
)
from .inference import (
    DualAEInference,
    FeatureDualAEInference,
    HybridAEInference,
    HybridDetectorBundle,
    compute_decision_score,
    compute_per_feature_mse,
    compute_per_image_mse,
)
from .robustness import (
    PerturbedAEDataset,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_resize_perturbation,
)
from .model import CAEConfig, ConvolutionalAutoencoder
from .trainer import (
    AETrainConfig,
    AETrainer,
    load_ae_from_checkpoint,
    resolve_device,
    set_seed,
)
from .loader import (
    create_ae_eval_loader,
    create_ae_loader,
    create_ai_ae_loader,
    create_ai_ae_test_loader,
    create_ai_ae_train_loader,
    create_ai_ae_val_loader,
    create_real_ae_loader,
    create_real_ae_test_loader,
    create_real_ae_train_loader,
    create_real_ae_val_loader,
)

__all__ = [
    "AEDataset",
    "AEDictAdapter",
    "RealAEDataset",
    "AIAEDataset",
    "create_ae_loader",
    "create_real_ae_loader",
    "create_ai_ae_loader",
    "create_ae_eval_loader",
    "create_real_ae_train_loader",
    "create_real_ae_val_loader",
    "create_real_ae_test_loader",
    "create_ai_ae_train_loader",
    "create_ai_ae_val_loader",
    "create_ai_ae_test_loader",
    "CAEConfig",
    "ConvolutionalAutoencoder",
    "AETrainConfig",
    "AETrainer",
    "load_ae_from_checkpoint",
    "resolve_device",
    "set_seed",
    "DualAEInference",
    "FeatureDualAEInference",
    "HybridAEInference",
    "HybridDetectorBundle",
    "compute_decision_score",
    "compute_per_feature_mse",
    "compute_per_image_mse",
    "build_ablation_summary",
    "compute_class_error_stats",
    "evaluate_by_generator",
    "select_validation_threshold",
    "evaluate_with_frozen_threshold",
    "save_score_table",
    "save_evaluation_plots",
    "save_selected_residual_visualizations",
    "MobileNetV3FeatureExtractor",
    "FeatureExtractorConfig",
    "EXTRACTOR_VERSION",
    "SUPPORTED_BACKBONES",
    "benchmark_backbone_and_hybrid",
    "measure_macs_and_flops",
    "InMemoryFeatureDataset",
    "extract_features_from_dataset",
    "save_feature_cache",
    "load_feature_cache",
    "FeatureAEConfig",
    "FeatureAutoencoder",
    "FeatureTrainConfig",
    "FeatureAETrainer",
    "load_feature_ae_from_checkpoint",
    "FUSION_FEATURE_COLUMNS",
    "FusionClassifier",
    "split_validation_for_fusion",
    "split_validation_three_way",
    "transform_fusion_features",
    "PerturbedAEDataset",
    "apply_jpeg_compression",
    "apply_resize_perturbation",
    "apply_gaussian_blur",
    "apply_gaussian_noise",
]
