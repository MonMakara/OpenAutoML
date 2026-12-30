"""Class imbalance diagnostics and validated configuration for future training folds."""

from typing import Any

import pandas as pd

from app.ml_engine.eda.target import compute_target_exploration
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ClassImbalanceConfig

IMBALANCE_INTEGRATION_RULES: tuple[str, ...] = (
    "Resampling is NEVER applied to the full dataset or to validation/test partitions.",
    "During future training (Milestone 6), resampling runs exclusively inside each training partition or CV training fold.",
    "Class weighting applies only to compatible estimators (e.g., Logistic Regression, Decision Tree, Random Forest).",
    "SMOTE requires strictly numerical/encoded inputs and more minority training observations than k_neighbors.",
    "Resampling does not guarantee improved generalization; evaluate with class-aware metrics such as F1 or PR-AUC.",
)

IMBALANCE_STRATEGIES_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "none",
        "label": "No Imbalance Treatment",
        "description": "Preserve natural class frequencies during training.",
        "trade_offs": "Minority classes may receive lower recall when severe imbalance exists.",
    },
    {
        "id": "class_weight",
        "label": "Balanced Class Weighting",
        "description": "Re-weight training loss inversely proportional to class frequencies without altering row counts.",
        "trade_offs": "Supported only by estimators that accept class_weight; may shift calibrated probabilities.",
    },
    {
        "id": "random_oversampling",
        "label": "Random Oversampling (Training Fold Only)",
        "description": "Duplicates minority-class examples inside training folds only.",
        "trade_offs": "Increases training time/memory and can risk overfitting repeated minority observations.",
    },
    {
        "id": "random_undersampling",
        "label": "Random Undersampling (Training Fold Only)",
        "description": "Subsamples majority-class examples inside training folds only.",
        "trade_offs": "Discards majority-class training information, which may hurt performance on small datasets.",
    },
    {
        "id": "smote",
        "label": "SMOTE Synthetic Oversampling (Training Fold Only)",
        "description": "Synthesizes interpolated minority examples in encoded numerical feature space inside training folds.",
        "trade_offs": "Increases compute cost, requires encoded features and minority_count > k_neighbors, and can generate noisy samples in overlapping regions.",
    },
)


def validate_imbalance_config(
    imbalance_config: ClassImbalanceConfig,
    *,
    problem_type: str,
    df: pd.DataFrame | None = None,
    target_column: str | None = None,
    train_minority_count: int | None = None,
    has_unencoded_categoricals: bool = False,
) -> dict[str, Any]:
    """Analyze target imbalance (read-only) and validate imbalance strategy configuration."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    target_imbalance: dict[str, Any] | None = None

    strategy = imbalance_config.strategy

    if problem_type == ProblemType.REGRESSION.value:
        if strategy != "none":
            errors.append(
                {
                    "code": "IMBALANCE_STRATEGY_NOT_APPLICABLE_TO_REGRESSION",
                    "message": (
                        f"Class imbalance strategy '{strategy}' applies only to classification "
                        "tasks; use strategy='none' for regression."
                    ),
                }
            )
        return {
            "valid": len(errors) == 0,
            "strategy": strategy,
            "target_imbalance": None,
            "errors": errors,
            "warnings": warnings,
            "integration_rules": list(IMBALANCE_INTEGRATION_RULES),
        }

    minority_count = train_minority_count
    if df is not None and target_column and target_column in df.columns:
        target_info = compute_target_exploration(df, target_column)
        cls_block = target_info.get("classification")
        if cls_block:
            target_imbalance = {
                "num_classes": cls_block["num_classes"],
                "majority_class": cls_block["majority_class"],
                "minority_class": cls_block["minority_class"],
                "imbalance_ratio": cls_block["imbalance_ratio"],
                "imbalance_level": cls_block["imbalance_level"],
                "class_distribution": cls_block["class_distribution"],
            }
            if minority_count is None and cls_block.get("minority_class"):
                minority_count = int(cls_block["minority_class"]["count"])

    if strategy == "smote":
        if minority_count is not None and minority_count <= imbalance_config.k_neighbors:
            errors.append(
                {
                    "code": "SMOTE_INSUFFICIENT_MINORITY_SAMPLES",
                    "message": (
                        f"SMOTE with k_neighbors={imbalance_config.k_neighbors} requires at least "
                        f"{imbalance_config.k_neighbors + 1} minority training observations, "
                        f"but only {minority_count} available."
                    ),
                }
            )
        if has_unencoded_categoricals:
            warnings.append(
                {
                    "code": "SMOTE_REQUIRES_ENCODED_FEATURES",
                    "message": (
                        "SMOTE operates in numerical feature space; ensure categorical features "
                        "are encoded in your preprocessing pipeline before training."
                    ),
                }
            )
        warnings.append(
            {
                "code": "SMOTE_COMPUTE_NOTICE",
                "message": "SMOTE increases training computation and runs strictly inside training folds.",
            }
        )
    elif strategy == "random_oversampling":
        warnings.append(
            {
                "code": "OVERSAMPLING_COMPUTE_NOTICE",
                "message": "Random oversampling increases training dataset size and compute cost.",
            }
        )
    elif strategy == "random_undersampling":
        warnings.append(
            {
                "code": "UNDERSAMPLING_DATA_LOSS_NOTICE",
                "message": "Random undersampling discards majority-class observations inside training folds.",
            }
        )
    elif strategy == "class_weight":
        warnings.append(
            {
                "code": "CLASS_WEIGHT_ESTIMATOR_NOTE",
                "message": (
                    "Class weighting applies to estimators supporting class_weight; "
                    "models without class_weight (such as KNN) will report this in training."
                ),
            }
        )
    elif (
        strategy == "none"
        and target_imbalance
        and target_imbalance.get("imbalance_level") == "severe"
    ):
        warnings.append(
            {
                "code": "SEVERE_IMBALANCE_UNHANDLED",
                "message": (
                    f"Severe class imbalance ({target_imbalance['imbalance_ratio']}:1) detected "
                    "with strategy='none'. Consider class weighting or class-aware metrics."
                ),
            }
        )

    return {
        "valid": len(errors) == 0,
        "strategy": strategy,
        "target_imbalance": target_imbalance,
        "errors": errors,
        "warnings": warnings,
        "integration_rules": list(IMBALANCE_INTEGRATION_RULES),
    }
