"""Domain-validated, leakage-safe numerical transformations (log, log1p, sqrt, power, clip)."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer

from app.ml_engine.eda.common import round_or_none
from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
    PreprocessingDomainError,
)


class NumericalTransformTransformer(BaseEstimator, TransformerMixin):
    """Domain-checked numerical transformations that never silently shift or emit NaN/Inf.

    Supports:
    - `log_transform`: `ln(x + shift)`, requires strictly positive `x + shift > 0`
    - `log1p_transform`: `ln(1 + x + shift)`, requires `x + shift >= 0`
    - `sqrt_transform`: `sqrt(x + shift)`, requires `x + shift >= 0`
    - `yeo_johnson`: training-fitted Yeo-Johnson PowerTransformer
    - `box_cox`: training-fitted Box-Cox PowerTransformer, requires strictly positive `x + shift > 0`
    - `clip_values`: explicit `[lower, upper]` numerical clipping
    """

    def __init__(
        self,
        operation: str,
        columns: list[str],
        *,
        shift: float = 0.0,
        lower: float | None = None,
        upper: float | None = None,
        target_column: str | None = None,
    ) -> None:
        self.operation = operation
        self.columns = columns
        self.shift = shift
        self.lower = lower
        self.upper = upper
        self.target_column = target_column

    def _validate_columns(self, X: pd.DataFrame) -> list[str]:
        if self.target_column and self.target_column in self.columns:
            raise PreprocessingCompatibilityError(
                f"Protected target column '{self.target_column}' cannot be transformed as a feature."
            )
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise PreprocessingCompatibilityError(
                f"Transformation column(s) not found in DataFrame: {', '.join(missing)}."
            )
        return list(self.columns)

    def _check_domain(self, col: str, values: np.ndarray) -> None:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return
        shifted = finite + float(self.shift)
        if self.operation in ("log_transform", "box_cox"):
            min_v = float(np.min(shifted))
            if min_v <= 0.0:
                raise PreprocessingDomainError(
                    f"{self.operation} requires strictly positive values (> 0) for '{col}', "
                    f"but minimum shifted value is {round_or_none(min_v)}. "
                    "Use Yeo-Johnson or specify an explicit reproducible 'shift' parameter."
                )
        elif self.operation in ("log1p_transform", "sqrt_transform"):
            min_v = float(np.min(shifted))
            if min_v < 0.0:
                raise PreprocessingDomainError(
                    f"{self.operation} requires non-negative values (>= 0) for '{col}', "
                    f"but minimum shifted value is {round_or_none(min_v)}. "
                    "Use Yeo-Johnson or specify an explicit reproducible 'shift' parameter."
                )

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NumericalTransformTransformer":
        del y
        cols = self._validate_columns(X)
        self.input_columns_: list[str] = cols
        self.power_transformers_: dict[str, PowerTransformer] = {}
        self.warnings_: list[str] = []

        if not np.isfinite(float(self.shift)):
            raise PreprocessingConfigError("shift must be a finite number.")

        if self.operation == "clip_values":
            if self.lower is None and self.upper is None:
                raise PreprocessingConfigError("clip_values requires lower and/or upper bound.")
            if self.lower is not None and self.upper is not None and self.lower >= self.upper:
                raise PreprocessingConfigError("clip_values requires lower < upper.")
            return self

        if self.operation not in (
            "log_transform",
            "log1p_transform",
            "sqrt_transform",
            "yeo_johnson",
            "box_cox",
        ):
            raise PreprocessingConfigError(f"Unsupported transformation '{self.operation}'.")

        for col in cols:
            arr = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float, copy=True)
            self._check_domain(col, arr)

            if self.operation in ("yeo_johnson", "box_cox"):
                finite = arr[np.isfinite(arr)]
                if finite.size < 2 or float(np.min(finite)) == float(np.max(finite)):
                    self.warnings_.append(
                        f"Column '{col}' is constant or has fewer than 2 finite values; "
                        f"{self.operation} skipped."
                    )
                    continue
                method = "yeo-johnson" if self.operation == "yeo_johnson" else "box-cox"
                pt = PowerTransformer(method=method, standardize=False)
                shifted_2d = (finite + float(self.shift)).reshape(-1, 1)
                pt.fit(shifted_2d)
                self.power_transformers_[col] = pt

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        shift_val = float(self.shift)

        for col in self.input_columns_:
            if col not in out.columns:
                continue
            arr = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float, copy=True)
            finite_mask = np.isfinite(arr)
            if not finite_mask.any():
                out[col] = arr
                continue

            if self.operation == "clip_values":
                result = arr.copy()
                result[finite_mask] = np.clip(
                    arr[finite_mask],
                    a_min=self.lower,
                    a_max=self.upper,
                )
                out[col] = result
                continue

            self._check_domain(col, arr)
            result = np.full_like(arr, np.nan, dtype=float)
            shifted = arr[finite_mask] + shift_val

            if self.operation == "log_transform":
                transformed = np.log(shifted)
            elif self.operation == "log1p_transform":
                transformed = np.log1p(shifted)
            elif self.operation == "sqrt_transform":
                transformed = np.sqrt(shifted)
            elif self.operation in ("yeo_johnson", "box_cox"):
                pt = self.power_transformers_.get(col)
                if pt is None:
                    transformed = shifted
                else:
                    transformed = pt.transform(shifted.reshape(-1, 1)).ravel()
            else:
                transformed = shifted

            if not np.all(np.isfinite(transformed)):
                raise PreprocessingDomainError(
                    f"Transformation '{self.operation}' produced non-finite values on '{col}'."
                )
            result[finite_mask] = transformed
            out[col] = result

        return out

    def summarize_distribution_change(
        self, before_df: pd.DataFrame, after_df: pd.DataFrame
    ) -> list[dict[str, Any]]:
        """Compare distribution metrics (mean, median, std, skewness) before and after."""
        summary: list[dict[str, Any]] = []
        for col in self.input_columns_:
            if col not in before_df.columns or col not in after_df.columns:
                continue
            b_series = pd.to_numeric(before_df[col], errors="coerce")
            a_series = pd.to_numeric(after_df[col], errors="coerce")
            b_fin = b_series[np.isfinite(b_series)]
            a_fin = a_series[np.isfinite(a_series)]
            summary.append(
                {
                    "column": col,
                    "operation": self.operation,
                    "before": {
                        "mean": round_or_none(b_fin.mean()) if len(b_fin) else None,
                        "median": round_or_none(b_fin.median()) if len(b_fin) else None,
                        "std": round_or_none(b_fin.std(ddof=1)) if len(b_fin) >= 2 else None,
                        "skewness": round_or_none(b_fin.skew()) if len(b_fin) >= 3 else None,
                    },
                    "after": {
                        "mean": round_or_none(a_fin.mean()) if len(a_fin) else None,
                        "median": round_or_none(a_fin.median()) if len(a_fin) else None,
                        "std": round_or_none(a_fin.std(ddof=1)) if len(a_fin) >= 2 else None,
                        "skewness": round_or_none(a_fin.skew()) if len(a_fin) >= 3 else None,
                    },
                }
            )
        return summary
