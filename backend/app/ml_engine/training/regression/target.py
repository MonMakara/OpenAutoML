"""Numerical target validation and metadata extraction for regression training."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.training.exceptions import TrainingCompatibilityError

EXTREME_TARGET_MAGNITUDE = 1e8


@dataclass(frozen=True)
class NumericalTargetInfo:
    """Validated numerical target array paired with descriptive metadata in original units."""

    values: np.ndarray
    target_column: str
    count: int
    min_value: float
    max_value: float
    mean_value: float
    median_value: float
    std_value: float
    has_negative: bool
    has_zero: bool
    is_constant: bool
    warnings: tuple[str, ...]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "target_column": self.target_column,
            "count": self.count,
            "min": round(self.min_value, 6),
            "max": round(self.max_value, 6),
            "mean": round(self.mean_value, 6),
            "median": round(self.median_value, 6),
            "std": round(self.std_value, 6),
            "has_negative": self.has_negative,
            "has_zero": self.has_zero,
            "is_constant": self.is_constant,
            "log_domain_valid": not self.has_negative and not self.has_zero,
            "log1p_domain_valid": not self.has_negative,
            "warnings": list(self.warnings),
        }


def validate_and_extract_regression_target(
    y: pd.Series | np.ndarray | list[Any],
    *,
    target_column: str = "target",
    require_non_constant: bool = True,
    min_observations: int = 2,
) -> NumericalTargetInfo:
    """Validate and extract finite float64 numerical targets without label encoding or imputation."""
    series = pd.Series(y)
    if len(series) < min_observations:
        raise TrainingCompatibilityError(
            f"Regression target '{target_column}' requires at least {min_observations} "
            f"observations, found {len(series)}."
        )

    if pd.api.types.is_bool_dtype(series):
        raise TrainingCompatibilityError(
            f"Regression target '{target_column}' has boolean dtype; regression requires "
            "numerical target values."
        )

    if series.isna().any():
        missing_n = int(series.isna().sum())
        raise TrainingCompatibilityError(
            f"Regression target '{target_column}' contains {missing_n} missing value(s); "
            "missing targets are never silently imputed."
        )

    # Reject raw booleans embedded in object series cleanly.
    if series.dtype == object:
        if any(isinstance(v, (bool, np.bool_)) for v in series.tolist()):
            raise TrainingCompatibilityError(
                f"Regression target '{target_column}' contains boolean values and cannot be "
                "treated as a continuous numerical target."
            )

    converted = pd.to_numeric(series, errors="coerce")
    if converted.isna().any():
        bad_n = int(converted.isna().sum())
        raise TrainingCompatibilityError(
            f"Regression target '{target_column}' contains {bad_n} non-numeric value(s) "
            "that cannot be converted to finite numbers."
        )

    arr = converted.to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        non_fin = int(np.sum(~np.isfinite(arr)))
        raise TrainingCompatibilityError(
            f"Regression target '{target_column}' contains {non_fin} non-finite (+/-Infinity) "
            "value(s)."
        )

    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    mean_v = float(np.mean(arr))
    median_v = float(np.median(arr))
    std_v = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    is_const = bool(min_v == max_v)
    has_neg = bool(np.any(arr < 0.0))
    has_zero = bool(np.any(arr == 0.0))

    warnings: list[str] = []
    if is_const:
        if require_non_constant:
            raise TrainingCompatibilityError(
                f"Regression target '{target_column}' is constant (value={min_v}); a meaningful "
                "regression model cannot be fitted on zero-variance targets."
            )
        warnings.append(
            f"Evaluation partition target '{target_column}' is constant (value={min_v}); "
            "R-squared and explained variance will be undefined."
        )

    if (
        max(abs(min_v), abs(max_v)) >= EXTREME_TARGET_MAGNITUDE
        or (max_v - min_v) >= EXTREME_TARGET_MAGNITUDE
    ):
        warnings.append(
            f"Target '{target_column}' spans an extreme numerical range ([{min_v:.3g}, {max_v:.3g}]); "
            "consider target standard_scale or log/Yeo-Johnson transformation for numerical stability."
        )

    if has_zero:
        warnings.append(
            f"Target '{target_column}' contains zero values; percentage metrics (MAPE) may be "
            "undefined on zero-target observations."
        )

    if has_neg:
        warnings.append(
            f"Target '{target_column}' contains negative values; logarithmic metrics (MSLE/RMSLE) "
            "and log/log1p/Box-Cox target transforms are unavailable."
        )

    return NumericalTargetInfo(
        values=arr,
        target_column=target_column,
        count=int(len(arr)),
        min_value=min_v,
        max_value=max_v,
        mean_value=mean_v,
        median_value=median_v,
        std_value=std_v,
        has_negative=has_neg,
        has_zero=has_zero,
        is_constant=is_const,
        warnings=tuple(warnings),
    )
