"""Cross-validation configuration registry, compatibility validator, and splitter factory."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from app.ml_engine.experiments.common import ProblemType, SplitInfeasibleError
from app.ml_engine.experiments.config import CrossValidationConfig

CV_GOVERNANCE_NOTE = (
    "Cross-validation runs strictly inside the training partition; the held-out test set "
    "never participates in CV. During future training, preprocessing, feature selection, "
    "resampling, and estimators must fit independently inside every training fold."
)

CV_STRATEGIES_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "kfold",
        "label": "K-Fold",
        "supported_problem_types": [
            "binary_classification",
            "multiclass_classification",
            "regression",
        ],
        "requires_groups": False,
        "supports_repeats": False,
        "supports_gap": False,
        "description": "Splits training data into K folds of approximately equal size.",
    },
    {
        "id": "stratified_kfold",
        "label": "Stratified K-Fold",
        "supported_problem_types": ["binary_classification", "multiclass_classification"],
        "requires_groups": False,
        "supports_repeats": False,
        "supports_gap": False,
        "description": "Preserves target class proportions in every training/validation fold.",
    },
    {
        "id": "repeated_kfold",
        "label": "Repeated K-Fold",
        "supported_problem_types": [
            "binary_classification",
            "multiclass_classification",
            "regression",
        ],
        "requires_groups": False,
        "supports_repeats": True,
        "supports_gap": False,
        "description": "Repeats K-Fold with distinct random shuffles to reduce variance on small datasets.",
    },
    {
        "id": "repeated_stratified_kfold",
        "label": "Repeated Stratified K-Fold",
        "supported_problem_types": ["binary_classification", "multiclass_classification"],
        "requires_groups": False,
        "supports_repeats": True,
        "supports_gap": False,
        "description": "Repeats Stratified K-Fold across multiple shuffles for stable classification estimates.",
    },
    {
        "id": "group_kfold",
        "label": "Group K-Fold",
        "supported_problem_types": [
            "binary_classification",
            "multiclass_classification",
            "regression",
        ],
        "requires_groups": True,
        "supports_repeats": False,
        "supports_gap": False,
        "description": "Keeps all observations from the same group strictly within one fold.",
    },
    {
        "id": "stratified_group_kfold",
        "label": "Stratified Group K-Fold",
        "supported_problem_types": ["binary_classification", "multiclass_classification"],
        "requires_groups": True,
        "supports_repeats": False,
        "supports_gap": False,
        "description": "Isolates groups across folds while approximating class stratification.",
    },
    {
        "id": "time_series_split",
        "label": "Time Series Split (Expanding Window)",
        "supported_problem_types": [
            "binary_classification",
            "multiclass_classification",
            "regression",
        ],
        "requires_groups": False,
        "supports_repeats": False,
        "supports_gap": True,
        "description": "Uses expanding chronological training windows followed by later validation folds.",
    },
)


def recommended_cv_config(
    problem_type: str, split_strategy: str = "random"
) -> CrossValidationConfig:
    """Return sensible default CV configuration for the given task and split strategy."""
    if split_strategy == "chronological":
        return CrossValidationConfig(
            enabled=True, strategy="time_series_split", n_splits=5, shuffle=False, random_state=None
        )
    if split_strategy == "group":
        strat = (
            "stratified_group_kfold"
            if problem_type != ProblemType.REGRESSION.value
            else "group_kfold"
        )
        return CrossValidationConfig(enabled=True, strategy=strat, n_splits=5, shuffle=False)
    if problem_type != ProblemType.REGRESSION.value:
        return CrossValidationConfig(enabled=True, strategy="stratified_kfold", n_splits=5)
    return CrossValidationConfig(enabled=True, strategy="kfold", n_splits=5)


def validate_cv_config(
    cv_config: CrossValidationConfig,
    *,
    problem_type: str,
    train_row_count: int,
    y_train: pd.Series | None = None,
    groups_train: pd.Series | None = None,
    split_strategy: str = "random",
) -> dict[str, Any]:
    """Validate CV configuration feasibility against the training partition."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not cv_config.enabled:
        return {
            "valid": True,
            "errors": [],
            "warnings": [
                {
                    "code": "CV_DISABLED",
                    "message": (
                        "Cross-validation is disabled. Ensure a validation split is configured "
                        "so test data is never used for model selection."
                    ),
                }
            ],
            "note": CV_GOVERNANCE_NOTE,
        }

    strat = cv_config.strategy
    n_splits = cv_config.n_splits
    is_cls = problem_type != ProblemType.REGRESSION.value

    if (
        strat in ("stratified_kfold", "repeated_stratified_kfold", "stratified_group_kfold")
        and not is_cls
    ):
        errors.append(
            {
                "code": "INCOMPATIBLE_CV_STRATEGY",
                "message": f"CV strategy '{strat}' is only valid for classification problems.",
            }
        )

    if train_row_count < n_splits:
        errors.append(
            {
                "code": "INSUFFICIENT_ROWS_FOR_CV",
                "message": (
                    f"Training partition has {train_row_count} row(s), fewer than requested "
                    f"n_splits={n_splits}."
                ),
            }
        )

    if (
        strat in ("stratified_kfold", "repeated_stratified_kfold")
        and y_train is not None
        and is_cls
    ):
        counts = y_train.dropna().astype(str).value_counts()
        min_cls = int(counts.min()) if len(counts) else 0
        if min_cls < n_splits:
            errors.append(
                {
                    "code": "INSUFFICIENT_CLASS_COUNT_FOR_CV",
                    "message": (
                        f"'{strat}' with n_splits={n_splits} requires at least {n_splits} training "
                        f"observations per class, but the rarest training class has {min_cls}."
                    ),
                }
            )

    if strat in ("group_kfold", "stratified_group_kfold"):
        if groups_train is None:
            errors.append(
                {
                    "code": "GROUP_COLUMN_REQUIRED_FOR_CV",
                    "message": f"'{strat}' requires a configured group_column.",
                }
            )
        else:
            n_groups = int(groups_train.dropna().astype(str).nunique())
            if n_groups < n_splits:
                errors.append(
                    {
                        "code": "INSUFFICIENT_GROUPS_FOR_CV",
                        "message": (
                            f"'{strat}' with n_splits={n_splits} requires at least {n_splits} "
                            f"unique training groups, found {n_groups}."
                        ),
                    }
                )

    if strat == "time_series_split":
        min_needed = n_splits + 1 + cv_config.gap
        if train_row_count < min_needed:
            errors.append(
                {
                    "code": "INSUFFICIENT_ROWS_FOR_TIME_SERIES_CV",
                    "message": (
                        f"time_series_split with n_splits={n_splits} and gap={cv_config.gap} "
                        f"requires at least {min_needed} training rows, found {train_row_count}."
                    ),
                }
            )

    if split_strategy == "chronological" and strat != "time_series_split":
        warnings.append(
            {
                "code": "NON_TEMPORAL_CV_ON_CHRONOLOGICAL_SPLIT",
                "message": (
                    "Using non-temporal CV on a chronological dataset may leak future information "
                    "across folds; consider 'time_series_split'."
                ),
            }
        )
    if split_strategy == "group" and strat not in ("group_kfold", "stratified_group_kfold"):
        warnings.append(
            {
                "code": "NON_GROUP_CV_ON_GROUP_SPLIT",
                "message": (
                    "Using non-group CV on a grouped dataset can leak group identities across CV folds; "
                    "consider 'group_kfold' or 'stratified_group_kfold'."
                ),
            }
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "total_fold_evaluations": n_splits * cv_config.n_repeats,
        "note": CV_GOVERNANCE_NOTE,
    }


def build_cv_splitter(cv_config: CrossValidationConfig) -> Any:
    """Instantiate a validated scikit-learn CV splitter from CrossValidationConfig."""
    if not cv_config.enabled:
        return None
    strat = cv_config.strategy
    rs = cv_config.random_state if cv_config.shuffle else None

    if strat == "kfold":
        return KFold(n_splits=cv_config.n_splits, shuffle=cv_config.shuffle, random_state=rs)
    if strat == "stratified_kfold":
        return StratifiedKFold(
            n_splits=cv_config.n_splits, shuffle=cv_config.shuffle, random_state=rs
        )
    if strat == "repeated_kfold":
        return RepeatedKFold(
            n_splits=cv_config.n_splits,
            n_repeats=cv_config.n_repeats,
            random_state=cv_config.random_state,
        )
    if strat == "repeated_stratified_kfold":
        return RepeatedStratifiedKFold(
            n_splits=cv_config.n_splits,
            n_repeats=cv_config.n_repeats,
            random_state=cv_config.random_state,
        )
    if strat == "group_kfold":
        return GroupKFold(n_splits=cv_config.n_splits)
    if strat == "stratified_group_kfold":
        return StratifiedGroupKFold(
            n_splits=cv_config.n_splits, shuffle=cv_config.shuffle, random_state=rs
        )
    if strat == "time_series_split":
        return TimeSeriesSplit(n_splits=cv_config.n_splits, gap=cv_config.gap)
    raise SplitInfeasibleError(f"Unsupported CV strategy '{strat}'.")


def _np_touch() -> int:
    return int(np.int64(0))
