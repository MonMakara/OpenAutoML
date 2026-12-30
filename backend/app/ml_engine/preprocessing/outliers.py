"""Leakage-safe outlier treatment (training-fitted clipping/flagging + Stage A row filter)."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from app.ml_engine.eda.common import round_or_none
from app.ml_engine.eda.outliers import compute_outlier_analysis
from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
)


def _extract_finite(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return numeric[np.isfinite(numeric)]


class OutlierTreatmentTransformer(BaseEstimator, TransformerMixin):
    """Leakage-safe feature-level outlier treatment fitted strictly on training data.

    Supports:
    - `preserve_outliers`: leaves values untouched
    - `iqr_clip`: learns IQR fences `[Q1 - k*IQR, Q3 + k*IQR]` on `fit` and clips on `transform`
    - `manual_clip`: clips to explicit `[lower, upper]` bounds
    - `zscore_flag`: learns training `(mean, std)` and adds `<col>__is_zscore_outlier`
    """

    def __init__(
        self,
        operation: str,
        columns: list[str],
        *,
        multiplier: float = 1.5,
        threshold: float = 3.0,
        lower: float | None = None,
        upper: float | None = None,
        target_column: str | None = None,
    ) -> None:
        self.operation = operation
        self.columns = columns
        self.multiplier = multiplier
        self.threshold = threshold
        self.lower = lower
        self.upper = upper
        self.target_column = target_column

    def _validate_columns(self, X: pd.DataFrame) -> list[str]:
        if self.target_column and self.target_column in self.columns:
            raise PreprocessingCompatibilityError(
                f"Protected target column '{self.target_column}' cannot undergo outlier treatment."
            )
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise PreprocessingCompatibilityError(
                f"Column(s) not found in input DataFrame: {', '.join(missing)}."
            )
        return list(self.columns)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OutlierTreatmentTransformer":
        del y
        cols = self._validate_columns(X)
        self.bounds_: dict[str, tuple[float | None, float | None]] = {}
        self.z_params_: dict[str, tuple[float, float] | None] = {}
        self.warnings_: list[str] = []

        if self.operation == "preserve_outliers":
            return self

        if self.operation == "manual_clip":
            if self.lower is None and self.upper is None:
                raise PreprocessingConfigError("manual_clip requires lower and/or upper bound.")
            if self.lower is not None and self.upper is not None and self.lower >= self.upper:
                raise PreprocessingConfigError("manual_clip requires lower < upper.")
            for col in cols:
                self.bounds_[col] = (
                    float(self.lower) if self.lower is not None else None,
                    float(self.upper) if self.upper is not None else None,
                )
            return self

        if self.operation == "iqr_clip":
            if self.multiplier < 0.5 or self.multiplier > 10.0:
                raise PreprocessingConfigError("iqr_clip multiplier must be between 0.5 and 10.0.")
            for col in cols:
                finite = _extract_finite(X[col])
                if finite.size < 4:
                    self.bounds_[col] = (None, None)
                    self.warnings_.append(
                        f"Column '{col}' has fewer than 4 finite values; IQR clipping skipped."
                    )
                    continue
                q1, q3 = np.percentile(finite, [25, 75])
                iqr = float(q3 - q1)
                if iqr == 0.0:
                    self.bounds_[col] = (None, None)
                    self.warnings_.append(
                        f"Column '{col}' has IQR=0 (constant or tied); IQR clipping skipped."
                    )
                    continue
                self.bounds_[col] = (
                    float(q1 - self.multiplier * iqr),
                    float(q3 + self.multiplier * iqr),
                )
            return self

        if self.operation == "zscore_flag":
            if self.threshold < 1.0 or self.threshold > 10.0:
                raise PreprocessingConfigError(
                    "zscore_flag threshold must be between 1.0 and 10.0."
                )
            for col in cols:
                finite = _extract_finite(X[col])
                if finite.size < 2:
                    self.z_params_[col] = None
                    self.warnings_.append(
                        f"Column '{col}' has fewer than 2 finite values; Z-score flags set to 0."
                    )
                    continue
                mean_val = float(np.mean(finite))
                std_val = float(np.std(finite, ddof=1))
                if std_val == 0.0 or not np.isfinite(std_val):
                    self.z_params_[col] = None
                    self.warnings_.append(
                        f"Column '{col}' has zero standard deviation; Z-score flags set to 0."
                    )
                    continue
                self.z_params_[col] = (mean_val, std_val)
            return self

        raise PreprocessingConfigError(f"Unsupported outlier operation '{self.operation}'.")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self.operation == "preserve_outliers":
            return out

        if self.operation in ("iqr_clip", "manual_clip"):
            for col, (low, high) in self.bounds_.items():
                if col not in out.columns or (low is None and high is None):
                    continue
                numeric = pd.to_numeric(out[col], errors="coerce")
                finite_mask = np.isfinite(numeric)
                clipped = numeric.copy()
                if finite_mask.any():
                    clipped.loc[finite_mask] = numeric.loc[finite_mask].clip(lower=low, upper=high)
                out[col] = clipped
            return out

        if self.operation == "zscore_flag":
            for col, params in self.z_params_.items():
                if col not in out.columns:
                    continue
                flag_col = f"{col}__is_zscore_outlier"
                if params is None:
                    out[flag_col] = 0
                    continue
                mean_val, std_val = params
                numeric = pd.to_numeric(out[col], errors="coerce")
                z = (numeric - mean_val) / std_val
                out[flag_col] = (np.isfinite(z) & (np.abs(z) > self.threshold)).astype(int)
            return out

        return out

    def summarize_impact(self, before_df: pd.DataFrame, after_df: pd.DataFrame) -> dict[str, Any]:
        """Compute before-and-after statistics and affected observation counts."""
        per_column: list[dict[str, Any]] = []
        for col in self.columns:
            if col not in before_df.columns:
                continue
            before_num = pd.to_numeric(before_df[col], errors="coerce")
            finite_before = before_num[np.isfinite(before_num)]
            n_valid = int(len(finite_before))

            if self.operation == "zscore_flag":
                flag_col = f"{col}__is_zscore_outlier"
                affected = int(after_df[flag_col].sum()) if flag_col in after_df.columns else 0
                after_num = before_num
            else:
                after_num = pd.to_numeric(after_df[col], errors="coerce")
                both_finite = np.isfinite(before_num) & np.isfinite(after_num)
                affected = int((before_num[both_finite] != after_num[both_finite]).sum())

            finite_after = after_num[np.isfinite(after_num)]
            per_column.append(
                {
                    "column": col,
                    "valid_count": n_valid,
                    "affected_count": affected,
                    "affected_percentage": round((affected / n_valid) * 100.0, 2)
                    if n_valid > 0
                    else 0.0,
                    "before": {
                        "min": round_or_none(finite_before.min()) if n_valid else None,
                        "max": round_or_none(finite_before.max()) if n_valid else None,
                        "mean": round_or_none(finite_before.mean()) if n_valid else None,
                        "median": round_or_none(finite_before.median()) if n_valid else None,
                    },
                    "after": {
                        "min": round_or_none(finite_after.min()) if len(finite_after) else None,
                        "max": round_or_none(finite_after.max()) if len(finite_after) else None,
                        "mean": round_or_none(finite_after.mean()) if len(finite_after) else None,
                        "median": round_or_none(finite_after.median())
                        if len(finite_after)
                        else None,
                    },
                }
            )

        return {
            "operation": self.operation,
            "columns": per_column,
            "warnings": list(self.warnings_),
        }


def remove_outlier_rows(
    df: pd.DataFrame,
    columns: list[str],
    *,
    method: str = "iqr",
    threshold: float = 1.5,
    target_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage A training-only outlier row removal. Never applied to validation/test/inference."""
    if target_column and target_column in columns:
        raise PreprocessingCompatibilityError(
            f"Protected target column '{target_column}' cannot be used for outlier row removal."
        )
    if method not in ("iqr", "zscore"):
        raise PreprocessingConfigError("method must be 'iqr' or 'zscore'.")

    eda_result = compute_outlier_analysis(
        df,
        columns=columns,
        method=method,
        iqr_multiplier=threshold if method == "iqr" else 1.5,
        z_threshold=threshold if method == "zscore" else 3.0,
    )

    keep_mask = pd.Series(True, index=df.index)
    for col_info in eda_result["columns"]:
        col = col_info["column"]
        numeric = pd.to_numeric(df[col], errors="coerce")
        finite = np.isfinite(numeric)
        if method == "iqr":
            iqr_block = col_info.get("iqr") or {}
            if iqr_block.get("applicable") and iqr_block.get("iqr", 0) != 0:
                low, high = iqr_block["lower_bound"], iqr_block["upper_bound"]
                is_out = finite & ((numeric < low) | (numeric > high))
                keep_mask &= ~is_out
        else:
            z_block = col_info.get("zscore") or {}
            if z_block.get("applicable") and z_block.get("std"):
                mean_v, std_v = z_block["mean"], z_block["std"]
                z = (numeric - mean_v) / std_v
                is_out = finite & (np.abs(z) > threshold)
                keep_mask &= ~is_out

    cleaned = df.loc[keep_mask].copy()
    original_rows = int(len(df))
    removed_rows = original_rows - int(len(cleaned))
    return cleaned, {
        "operation": "remove_outlier_rows",
        "method": method,
        "threshold": threshold,
        "columns": columns,
        "original_row_count": original_rows,
        "removed_row_count": removed_rows,
        "remaining_row_count": int(len(cleaned)),
        "removed_percentage": round((removed_rows / original_rows) * 100.0, 2)
        if original_rows > 0
        else 0.0,
        "note": (
            "Outlier row removal is restricted to training preparation only and is never "
            "applied automatically to validation, test, or inference rows."
        ),
    }
