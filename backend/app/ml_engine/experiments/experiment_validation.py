"""Comprehensive training-readiness validator aggregating target, feature, split, CV, and metric checks."""

from typing import Any

import pandas as pd

from app.ml_engine.experiments.common import (
    ExperimentCompatibilityError,
    ExperimentStatus,
    ProblemType,
    SplitInfeasibleError,
)
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.experiments.cross_validation import validate_cv_config
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.feature_validation import validate_feature_selection
from app.ml_engine.experiments.imbalance import validate_imbalance_config
from app.ml_engine.experiments.metrics_registry import validate_metrics_config
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset
from app.ml_engine.experiments.resources import validate_resource_config
from app.ml_engine.experiments.target_validation import validate_target_column
from app.ml_engine.preprocessing.config import PreprocessingConfig


def _tag_items(items: list[dict[str, Any]], section: str) -> list[dict[str, Any]]:
    return [{"section": section, **item} for item in items]


def validate_experiment_readiness(
    df: pd.DataFrame,
    experiment_config: ExperimentConfig,
    *,
    dataset_checksum: str | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Validate whether an ML experiment configuration is structurally and statistically ready.

    Distinguishes blocking `errors`, advisory `warnings`, and explanatory `info`.
    Never computes an arbitrary readiness percentage score.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    info: list[str] = []

    if (
        dataset_checksum
        and experiment_config.dataset_checksum
        and experiment_config.dataset_checksum != dataset_checksum
    ):
        warnings.append(
            {
                "section": "dataset",
                "code": "DATASET_CHECKSUM_CHANGED",
                "message": (
                    "Experiment references a different dataset checksum than the current stored "
                    "dataset; regenerate splits and verify compatibility."
                ),
            }
        )

    effective_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    problem_type = experiment_config.problem_type.value
    target_col = experiment_config.target_column

    # 1. Target validation.
    target_res = validate_target_column(
        df,
        target_col,
        problem_type,
        missing_target_policy=experiment_config.missing_target_policy,
    )
    errors.extend(_tag_items(target_res["errors"], "target"))
    warnings.extend(_tag_items(target_res["warnings"], "target"))
    info.extend(target_res["info"])

    # 2. Feature selection & preprocessing compatibility.
    feat_res = validate_feature_selection(
        df,
        target_column=target_col,
        selected_features=experiment_config.selected_features,
        excluded_features=experiment_config.excluded_features,
        group_column=experiment_config.split.group_column,
        time_column=experiment_config.split.time_column,
        include_split_columns_as_features=experiment_config.split.include_split_columns_as_features,
        preprocessing_config=effective_prep,
    )
    errors.extend(_tag_items(feat_res["errors"], "features"))
    warnings.extend(_tag_items(feat_res["warnings"], "features"))
    info.extend(feat_res["info"])

    # 3. Splitting feasibility + CV check against actual training partition.
    split_feasible = False
    estimated_partitions: dict[str, int] | None = None
    cv_res: dict[str, Any] = {"valid": True, "errors": [], "warnings": []}
    train_minority_count: int | None = None

    if target_res["valid"] and feat_res["valid"]:
        try:
            view = prepare_eligible_dataset(
                df,
                target_column=target_col,
                problem_type=problem_type,
                selected_features=feat_res["effective_features"],
                missing_target_policy=experiment_config.missing_target_policy,
                group_column=experiment_config.split.group_column,
                time_column=experiment_config.split.time_column,
            )
            split_preview = generate_dataset_split(
                view,
                experiment_config.split,
                problem_type=problem_type,
            )
            split_feasible = True
            estimated_partitions = {
                "train": len(split_preview.train_indices),
                "validation": len(split_preview.validation_indices),
                "test": len(split_preview.test_indices),
                "excluded": len(split_preview.excluded_rows),
            }

            y_train = df.iloc[split_preview.train_indices][target_col]
            groups_train = (
                df.iloc[split_preview.train_indices][experiment_config.split.group_column]
                if experiment_config.split.group_column
                and experiment_config.split.group_column in df.columns
                else None
            )
            if problem_type != ProblemType.REGRESSION.value:
                tr_counts = y_train.dropna().astype(str).value_counts()
                train_minority_count = int(tr_counts.min()) if len(tr_counts) else 0

            cv_res = validate_cv_config(
                experiment_config.cross_validation,
                problem_type=problem_type,
                train_row_count=len(split_preview.train_indices),
                y_train=y_train,
                groups_train=groups_train,
                split_strategy=experiment_config.split.strategy,
            )
            errors.extend(_tag_items(cv_res["errors"], "cross_validation"))
            warnings.extend(_tag_items(cv_res["warnings"], "cross_validation"))
        except (ExperimentCompatibilityError, SplitInfeasibleError) as exc:
            errors.append(
                {
                    "section": "split",
                    "code": "SPLIT_INFEASIBLE",
                    "message": str(exc),
                }
            )
    else:
        # Still run basic CV strategy compatibility checks even when target/features failed.
        cv_res = validate_cv_config(
            experiment_config.cross_validation,
            problem_type=problem_type,
            train_row_count=max(int(len(df) * experiment_config.split.train_size), 1),
            split_strategy=experiment_config.split.strategy,
        )
        errors.extend(_tag_items(cv_res["errors"], "cross_validation"))
        warnings.extend(_tag_items(cv_res["warnings"], "cross_validation"))

    # 4. Metrics compatibility.
    cls_summary = (target_res.get("summary") or {}).get("classification") or {}
    is_imbalanced = bool(
        cls_summary.get("imbalance_ratio") and cls_summary["imbalance_ratio"] >= 3.0
    )
    y_col_series = df[target_col] if target_col in df.columns else None
    metrics_res = validate_metrics_config(
        experiment_config.metrics,
        problem_type=problem_type,
        y_series=y_col_series,
        is_imbalanced=is_imbalanced,
    )
    errors.extend(_tag_items(metrics_res["errors"], "metrics"))
    warnings.extend(_tag_items(metrics_res["warnings"], "metrics"))

    # 5. Class imbalance configuration.
    has_unencoded_cats = any(
        f["detected_type"] in ("categorical", "boolean", "text")
        for f in feat_res.get("feature_details", [])
    ) and not (
        effective_prep is not None
        and any(s.enabled and s.category == "encoding" for s in effective_prep.steps)
    )
    imb_res = validate_imbalance_config(
        experiment_config.imbalance,
        problem_type=problem_type,
        df=df if target_col in df.columns else None,
        target_column=target_col,
        train_minority_count=train_minority_count,
        has_unencoded_categoricals=has_unencoded_cats,
    )
    errors.extend(_tag_items(imb_res["errors"], "imbalance"))
    warnings.extend(_tag_items(imb_res["warnings"], "imbalance"))

    # 6. Resource configuration.
    res_res = validate_resource_config(experiment_config.resources)
    warnings.extend(_tag_items(res_res["warnings"], "resources"))

    ready = len(errors) == 0
    status = ExperimentStatus.READY_FOR_TRAINING.value if ready else ExperimentStatus.INVALID.value

    return {
        "ready_for_training": ready,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "effective_features": feat_res["effective_features"],
        "split_feasible": split_feasible,
        "estimated_partitions": estimated_partitions,
        "sections": {
            "target": {"valid": target_res["valid"]},
            "features": {"valid": feat_res["valid"]},
            "split": {"valid": split_feasible},
            "cross_validation": {"valid": cv_res["valid"]},
            "metrics": {"valid": metrics_res["valid"]},
            "imbalance": {"valid": imb_res["valid"]},
            "resources": {"valid": res_res["valid"]},
        },
        "readiness_note": (
            "Experiment ready for model training. Readiness confirms configuration validity and "
            "leakage-safe boundaries; it does not guarantee predictive model accuracy. Actual "
            "model training will execute in Milestone 6."
            if ready
            else "Resolve all blocking validation errors above before marking this experiment ready."
        ),
    }
