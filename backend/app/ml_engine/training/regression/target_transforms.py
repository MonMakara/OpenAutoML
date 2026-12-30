"""Optional, training-only numerical target transformations returning original-unit predictions."""

from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import PowerTransformer, StandardScaler

from app.ml_engine.training.configuration import TargetTransformConfig
from app.ml_engine.training.exceptions import TrainingCompatibilityError

TARGET_TRANSFORMS_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "none",
        "label": "No Target Transformation",
        "domain": "Any finite numerical target.",
        "description": "Fit and predict directly in the original target units.",
    },
    {
        "id": "log",
        "label": "Natural Log (ln(y))",
        "domain": "Strictly positive training targets (y > 0).",
        "description": "Stabilizes right-skewed positive targets; inverse exp() returns original units.",
    },
    {
        "id": "log1p",
        "label": "Log1p (ln(1 + y))",
        "domain": "Non-negative training targets (y >= 0).",
        "description": "Stabilizes right-skewed count/amount targets including zero; inverse expm1() returns original units.",
    },
    {
        "id": "standard_scale",
        "label": "Standard Scaling (Training Mean/Std)",
        "domain": "Any finite numerical target with non-zero variance.",
        "description": "Centers and scales training targets (helpful for SVR/Huber); predictions invert back to original units.",
    },
    {
        "id": "yeo_johnson",
        "label": "Yeo-Johnson Power Transform",
        "domain": "Any finite numerical target (negative, zero, or positive).",
        "description": "Training-fitted power transform normalizing skewed targets; inverse returns original units.",
    },
    {
        "id": "box_cox",
        "label": "Box-Cox Power Transform",
        "domain": "Strictly positive training targets (y > 0).",
        "description": "Training-fitted Box-Cox power transform for strictly positive skewed targets; inverse returns original units.",
    },
)


def validate_target_transform_domain(
    transform_config: TargetTransformConfig,
    y_train: np.ndarray,
) -> None:
    """Strictly verify target domain without silently shifting values."""
    method = transform_config.method
    arr = np.asarray(y_train, dtype=np.float64)
    if method == "none":
        return
    if not np.all(np.isfinite(arr)):
        raise TrainingCompatibilityError(
            f"Target transformation '{method}' requires finite numerical targets."
        )
    if method in ("log", "box_cox") and bool(np.any(arr <= 0.0)):
        raise TrainingCompatibilityError(
            f"Target transformation '{method}' requires strictly positive target values (y > 0). "
            "OpenAutoML does not silently shift target values; choose 'yeo_johnson', "
            "'standard_scale', or 'none' instead."
        )
    if method == "log1p" and bool(np.any(arr < 0.0)):
        raise TrainingCompatibilityError(
            "Target transformation 'log1p' requires non-negative target values (y >= 0). "
            "OpenAutoML does not silently shift target values; choose 'yeo_johnson' or 'none'."
        )


def wrap_regressor_with_target_transform(
    estimator: Any,
    transform_config: TargetTransformConfig,
    y_train: np.ndarray,
    *,
    is_baseline: bool = False,
) -> tuple[Any, list[str]]:
    """Wrap a regression estimator with a training-only `TransformedTargetRegressor` if requested."""
    method = transform_config.method
    if method == "none" or is_baseline:
        return estimator, []

    validate_target_transform_domain(transform_config, y_train)

    if method == "log":
        wrapped = TransformedTargetRegressor(
            regressor=estimator,
            func=np.log,
            inverse_func=np.exp,
            check_inverse=False,
        )
    elif method == "log1p":
        wrapped = TransformedTargetRegressor(
            regressor=estimator,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
    elif method == "standard_scale":
        wrapped = TransformedTargetRegressor(
            regressor=estimator,
            transformer=StandardScaler(),
            check_inverse=False,
        )
    elif method == "yeo_johnson":
        wrapped = TransformedTargetRegressor(
            regressor=estimator,
            transformer=PowerTransformer(method="yeo-johnson", standardize=True),
            check_inverse=False,
        )
    elif method == "box_cox":
        wrapped = TransformedTargetRegressor(
            regressor=estimator,
            transformer=PowerTransformer(method="box-cox", standardize=True),
            check_inverse=False,
        )
    else:
        raise TrainingCompatibilityError(f"Unsupported target transformation '{method}'.")

    notes = [
        f"Applied training-only target transformation '{method}'; predictions and metrics are "
        "automatically inverted back into original target units."
    ]
    return wrapped, notes
