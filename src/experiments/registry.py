"""Phase 3 — Experiment Registry & Curated Experiment Definitions.

Provides an explicit, configurable registry where experiments can be defined,
inspected, filtered by group/pipeline, and executed independently without
generating blind Cartesian combinations.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional

from .config import ExperimentConfig


class ExperimentRegistry:
    """Registry of explicitly configured experiments."""

    def __init__(self) -> None:
        self._experiments: Dict[str, ExperimentConfig] = {}

    def register(self, config: ExperimentConfig, overwrite: bool = False) -> ExperimentConfig:
        if config.experiment_id in self._experiments and not overwrite:
            raise ValueError(
                f"Duplicate experiment_id '{config.experiment_id}' in registry."
            )
        self._experiments[config.experiment_id] = config
        return config

    def register_many(
        self, configs: Iterable[ExperimentConfig], overwrite: bool = False
    ) -> List[ExperimentConfig]:
        return [self.register(c, overwrite=overwrite) for c in configs]

    def get(self, experiment_id: str) -> ExperimentConfig:
        if experiment_id not in self._experiments:
            raise KeyError(
                f"Experiment '{experiment_id}' not found. "
                f"Available: {sorted(self._experiments.keys())}"
            )
        return self._experiments[experiment_id]

    def list_ids(
        self,
        pipeline: Optional[str] = None,
        group: Optional[str] = None,
    ) -> List[str]:
        return [c.experiment_id for c in self.filter(pipeline=pipeline, group=group)]

    def filter(
        self,
        pipeline: Optional[str] = None,
        group: Optional[str] = None,
        resolution: Optional[int] = None,
        train_fraction: Optional[float] = None,
    ) -> List[ExperimentConfig]:
        out: List[ExperimentConfig] = []
        for cfg in self._experiments.values():
            if pipeline is not None and cfg.pipeline != pipeline:
                continue
            if group is not None and cfg.group != group:
                continue
            if resolution is not None and cfg.resolution != resolution:
                continue
            if train_fraction is not None and cfg.train_fraction != train_fraction:
                continue
            out.append(cfg)
        return out

    def __len__(self) -> int:
        return len(self._experiments)

    def __contains__(self, experiment_id: str) -> bool:
        return experiment_id in self._experiments


def build_default_registry() -> ExperimentRegistry:
    """Build the curated project experiment registry (no blind Cartesian product)."""
    reg = ExperimentRegistry()

    # ------------------------------------------------------------------
    # 1. Forensic Pipeline Experiments (XGBoost, CatBoost, LogReg, TinyMLP).
    #    LightGBM is removed from future experiment generation (Phase 2,
    #    2026-12-06). Historical LightGBM artifacts and their loading code are
    #    preserved for inspection only.
    # ------------------------------------------------------------------
    forensic_models = (
        (
            "xgboost",
            "xgb",
            {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 6,
                "max_bin": 256,
                "n_jobs": 4,
                "early_stopping_rounds": 50,
            },
            "XGBoost-CPU",
        ),
        (
            "catboost",
            "catboost",
            {
                "iterations": 500,
                "learning_rate": 0.05,
                "depth": 6,
                "thread_count": 4,
                "early_stopping_rounds": 50,
            },
            "CatBoost-CPU",
        ),
        (
            "logistic_regression",
            "logreg",
            {
                "c_grid": [0.01, 0.1, 1.0, 10.0],
                "max_iter": 1000,
            },
            "LogisticRegression-CPU",
        ),
    )
    for arch, tag, params, desc in forensic_models:
        for budget in (111, 64, 32, 16, 8):
            reg.register(
                ExperimentConfig(
                    experiment_id=f"forensic_{tag}_default_b{budget}_r256_f100",
                    pipeline="forensic",
                    resolution=256,
                    train_fraction=1.0,
                    feature_representation={"budget": budget},
                    model_architecture=arch,
                    model_variant="default",
                    model_params=dict(params),
                    batch_size=256,
                    max_epochs=1,
                    group="forensic_budgets",
                    notes=f"{desc} on mRMR {budget}-feature forensic budget at 256x256.",
                )
            )

    for variant, hidden in (("small", [64, 32]), ("large", [256, 128, 64])):
        reg.register(
            ExperimentConfig(
                experiment_id=f"forensic_mlp_{variant}_b111_r256_f100",
                pipeline="forensic",
                resolution=256,
                train_fraction=1.0,
                feature_representation={"budget": 111},
                model_architecture="tiny_mlp",
                model_variant=variant,
                model_params={"hidden_dims": hidden, "dropout": 0.2},
                optimizer={"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4},
                batch_size=128,
                max_epochs=40,
                group="forensic_models",
                notes=f"TinyMLP-{variant} on 111 forensic features at 256x256.",
            )
        )

    # Individual forensic branches & meaningful branch combinations (canonical 256x256).
    # Non-PCA baselines for the Phase 2 PCA study, paired with the two PCA-study
    # families (XGBoost + LogReg). The full-111 baselines already exist at
    # forensic_{xgb,logreg}_default_b111_r256_f100 and are not duplicated here.
    branch_specs = [
        ("branch_A", ["A"], "Branch A (Frequency & Synthbuster, 34 features)"),
        ("branch_B", ["B"], "Branch B (3-level Haar Wavelet, 30 features)"),
        ("branch_C_LBP", ["C_LBP"], "Branch C_LBP (Uniform LBP Texture, 16 features)"),
        ("branch_D_MFR", ["D_MFR"], "Branch D_MFR (Median Filter Residual, 5 features)"),
        ("branch_E", ["E"], "Branch E (JPEG/DCT/Phase/Grid, 26 features)"),
        ("branch_AB", ["A", "B"], "Combined Branches A + B (64 features)"),
        ("branch_ABE", ["A", "B", "E"], "Combined Branches A + B + E (90 features)"),
        ("branch_ABCD", ["A", "B", "C_LBP", "D_MFR"], "Combined Branches A + B + C_LBP + D_MFR (85 features)"),
    ]
    pca_study_models = (
        ("xgboost", "xgb", forensic_models[0][2], "XGBoost-CPU"),
        ("logistic_regression", "logreg", forensic_models[2][2], "LogisticRegression-CPU"),
    )
    for tag, branch_list, desc in branch_specs:
        for arch, tag_m, params, desc_m in pca_study_models:
            reg.register(
                ExperimentConfig(
                    experiment_id=f"forensic_{tag_m}_default_{tag}_f100",
                    pipeline="forensic",
                    resolution=256,
                    train_fraction=1.0,
                    feature_representation={"branches": branch_list},
                    model_architecture=arch,
                    model_variant="default",
                    model_params=dict(params),
                    batch_size=256,
                    max_epochs=1,
                    group="forensic_branches",
                    notes=f"{desc_m} on {desc} (non-PCA baseline for the PCA study).",
                )
            )

    # ------------------------------------------------------------------
    # 1b. PCA dimensionality-reduction study (Phase 2).
    # Component rule (documented, non-arbitrary): for source dim d,
    #   k50 = max(2, d // 2), k75 = max(3, (3 * d) // 4)
    # i.e. ~50% and ~75% retention. Always valid (k < d), meaningful
    # reduction, deduplicated, 2 configs per representation.
    # PCA is fit on TRAIN only (src/training/feature_pca.py).
    # ------------------------------------------------------------------
    pca_reps = [
        ("branch_A", ["A"], 34),
        ("branch_B", ["B"], 30),
        ("branch_C_LBP", ["C_LBP"], 16),
        ("branch_D_MFR", ["D_MFR"], 5),
        ("branch_E", ["E"], 26),
        ("branch_AB", ["A", "B"], 64),
        ("branch_ABE", ["A", "B", "E"], 90),
        ("branch_ABCD", ["A", "B", "C_LBP", "D_MFR"], 85),
        ("b111", None, 111),  # full 111-feature bank ({"budget": 111})
    ]
    for tag, branch_list, dim in pca_reps:
        for k in sorted({max(2, dim // 2), max(3, (3 * dim) // 4)}):
            if branch_list is not None:
                rep = {
                    "branches": list(branch_list),
                    "pca": {"n_components": k, "scaler": "standard"},
                }
                id_str = f"forensic_{{}}_default_{tag}_pca{k}_f100"
            else:
                rep = {
                    "budget": 111,
                    "pca": {"n_components": k, "scaler": "standard"},
                }
                id_str = f"forensic_{{}}_default_b111_pca{k}_r256_f100"
            for arch, tag_m, params, desc_m in pca_study_models:
                reg.register(
                    ExperimentConfig(
                        experiment_id=id_str.format(tag_m),
                        pipeline="forensic",
                        resolution=256,
                        train_fraction=1.0,
                        feature_representation=rep,
                        model_architecture=arch,
                        model_variant="default",
                        model_params=dict(params),
                        batch_size=256,
                        max_epochs=1,
                        group="forensic_pca",
                        notes=(
                            f"{desc_m} on PCA(k={k}) of {tag} ({dim} features, "
                            f"train-only scaler+PCA, ~{k / dim:.0%} retention)."
                        ),
                    )
                )

    # Data-fraction study (Phase 2 redesign): 10% and 25% fractions removed;
    # 100% duplicates avoided (see forensic_budgets at b111). f50/f75 retained
    # with the retained model families.
    for arch, tag, params, desc in forensic_models:
        for frac, tag_f in ((0.5, "50"), (0.75, "75")):
            reg.register(
                ExperimentConfig(
                    experiment_id=f"forensic_{tag}_default_b111_r256_f{tag_f}",
                    pipeline="forensic",
                    resolution=256,
                    train_fraction=frac,
                    feature_representation={"budget": 111},
                    model_architecture=arch,
                    model_variant="default",
                    model_params=dict(params),
                    batch_size=256,
                    max_epochs=1,
                    group="forensic_fractions",
                    notes=f"{desc} on {tag_f}% stratified training subset.",
                )
            )

    # ------------------------------------------------------------------
    # 2. RGB Pipeline Experiments (RGB-only and RGB+PiD; no active Lab inputs)
    # Distinct v2 IDs prevent collisions with historical mode-based outputs.
    # ------------------------------------------------------------------
    rgb_pid_rep = {"input": "rgb_pid", "channel_order": ["R", "G", "B", "PiD_R", "PiD_G", "PiD_B"]}
    rgb_opt = {"name": "adamw", "lr": 3e-4, "weight_decay": 1e-4}

    reg.register(
        ExperimentConfig(
            experiment_id="rgb_v2_mobilenet_v3_small_rgb_r256_f100",
            pipeline="rgb", resolution=256, train_fraction=1.0,
            feature_representation={"input": "rgb", "channel_order": ["R", "G", "B"]},
            model_architecture="mobilenet_v3", model_variant="small",
            model_params={"pretrained": False, "dropout": 0.2}, optimizer=dict(rgb_opt),
            batch_size=32, max_epochs=20, group="rgb_baselines",
            notes="Independent three-channel MobileNetV3-Small RGB baseline at 256x256.",
        )
    )
    reg.register(
        ExperimentConfig(
            experiment_id="rgb_v2_mobilenet_v3_small_rgb_pid_r256_f100",
            pipeline="rgb", resolution=256, train_fraction=1.0,
            feature_representation=dict(rgb_pid_rep),
            model_architecture="mobilenet_v3", model_variant="small",
            model_params={"pretrained": False, "dropout": 0.2}, optimizer=dict(rgb_opt),
            batch_size=32, max_epochs=20, group="rgb_baselines",
            notes="MobileNetV3-Small on RGB followed by the three exact PiD residual channels at 256x256.",
        )
    )

    for arch, variant, tag in (
        ("mobilenet_v3", "large", "mobilenet_v3_large"),
        ("shufflenet_v2", "small", "shufflenet_v2_small"),
        ("shufflenet_v2", "large", "shufflenet_v2_large"),
    ):
        reg.register(
            ExperimentConfig(
                experiment_id=f"rgb_v2_{tag}_rgb_pid_r256_f100",
                pipeline="rgb", resolution=256, train_fraction=1.0,
                feature_representation=dict(rgb_pid_rep),
                model_architecture=arch, model_variant=variant,
                model_params={"pretrained": False, **({"dropout": 0.2} if arch == "mobilenet_v3" else {})},
                optimizer=dict(rgb_opt), batch_size=32, max_epochs=20,
                group="rgb_backbones",
                notes=f"{tag.replace('_', ' ').title()} on RGB plus exact PiD residual channels at 256x256.",
            )
        )

    for res in (128, 192, 224):
        reg.register(
            ExperimentConfig(
                experiment_id=f"rgb_v2_mobilenet_v3_small_rgb_pid_r{res}_f100",
                pipeline="rgb", resolution=res, train_fraction=1.0,
                feature_representation=dict(rgb_pid_rep),
                model_architecture="mobilenet_v3", model_variant="small",
                model_params={"pretrained": False, "dropout": 0.2}, optimizer=dict(rgb_opt),
                batch_size=32, max_epochs=20, group="rgb_resolutions",
                notes=f"MobileNetV3-Small RGB+PiD at {res}x{res}; canonical RGB is resized before PiD extraction.",
            )
        )

    for frac, tag in ((0.1, "10"), (0.25, "25"), (0.5, "50")):
        reg.register(
            ExperimentConfig(
                experiment_id=f"rgb_v2_mobilenet_v3_small_rgb_pid_r256_f{tag}",
                pipeline="rgb", resolution=256, train_fraction=frac,
                feature_representation=dict(rgb_pid_rep),
                model_architecture="mobilenet_v3", model_variant="small",
                model_params={"pretrained": False, "dropout": 0.2}, optimizer=dict(rgb_opt),
                batch_size=32, max_epochs=20, group="rgb_fractions",
                notes=f"MobileNetV3-Small RGB+PiD with a {tag}% stratified training subset at 256x256.",
            )
        )

    # ------------------------------------------------------------------
    # 3. Existing Hybrid AE v2 Experiments (5 planned experiments, preserved)
    # ------------------------------------------------------------------
    ae_specs = [
        ("ae_pixel_only", "ae", "cae", "default", {"ae_mode": "pixel"}, "Pixel-only dual CAE baseline"),
        ("ae_feature_small", "ae", "feature_ae", "small", {"ae_mode": "feature", "backbone": "mobilenet_v3_small"}, "Feature-only AE (MobileNetV3-Small)"),
        ("ae_feature_large", "ae", "feature_ae", "large", {"ae_mode": "feature", "backbone": "mobilenet_v3_large"}, "Feature-only AE (MobileNetV3-Large)"),
        ("hybrid_ae_v2_small", "hybrid", "hybrid_ae_v2", "small", {"ae_mode": "hybrid", "backbone": "mobilenet_v3_small", "fusion_subset": "all_6"}, "Hybrid AE v2 (MobileNetV3-Small)"),
        ("hybrid_ae_v2_large", "hybrid", "hybrid_ae_v2", "large", {"ae_mode": "hybrid", "backbone": "mobilenet_v3_large", "fusion_subset": "all_6"}, "Hybrid AE v2 (MobileNetV3-Large)"),
    ]
    for exp_id, pipe, arch, var, rep, note in ae_specs:
        reg.register(
            ExperimentConfig(
                experiment_id=exp_id,
                pipeline=pipe,  # type: ignore[arg-type]
                resolution=256,
                train_fraction=1.0,
                feature_representation=rep,
                model_architecture=arch,
                model_variant=var,
                batch_size=8 if pipe == "hybrid" or arch == "cae" else 64,
                max_epochs=100,
                validation_protocol="ae_three_way_split",
                group="ae_v2",
                notes=note,
            )
        )

    return reg
