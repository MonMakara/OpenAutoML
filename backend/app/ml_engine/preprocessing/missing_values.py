"""Leakage-safe missing value handling (fit-only-on-train imputers + row-level helpers)."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
    PreprocessingDomainError,
)


class MissingValueImputer(BaseEstimator, TransformerMixin):
    """Leakage-safe, DataFrame-preserving missing value imputer and indicator generator.

    Supports:
    - `preserve_missing`
    - `impute_mean` (numerical)
    - `impute_median` (numerical)
    - `impute_most_frequent` (numerical, categorical, boolean, text)
    - `impute_constant` (validated against column type)
    - `add_missing_indicator` (adds `<col>__was_missing` binary feature)
    - `drop_missing_columns` (learns columns exceeding `threshold_percentage` on fit only)
    """

    def __init__(
        self,
        operation: str,
        columns: list[str] | None = None,
        fill_value: Any = None,
        threshold_percentage: float = 50.0,
        target_column: str | None = None,
    ) -> None:
        self.operation = operation
        self.columns = columns
        self.fill_value = fill_value
        self.threshold_percentage = threshold_percentage
        self.target_column = target_column

    def _resolve_columns(self, X: pd.DataFrame) -> list[str]:
        cols = list(self.columns) if self.columns else [str(c) for c in X.columns]
        if self.target_column and self.target_column in cols:
            raise PreprocessingCompatibilityError(
                f"Protected target column '{self.target_column}' cannot be imputed as a feature."
            )
        missing_cols = [c for c in cols if c not in X.columns]
        if missing_cols:
            raise PreprocessingCompatibilityError(
                f"Column(s) not found in input DataFrame: {', '.join(missing_cols)}."
            )
        return cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MissingValueImputer":
        del y
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingCompatibilityError("MissingValueImputer expects a pandas DataFrame.")

        self.fill_values_: dict[str, Any] = {}
        self.columns_to_drop_: list[str] = []
        self.indicator_columns_: list[str] = []
        self.warnings_: list[str] = []

        if self.operation == "preserve_missing":
            return self

        if self.operation == "drop_missing_columns":
            if self.threshold_percentage <= 0 or self.threshold_percentage > 100:
                raise PreprocessingConfigError("threshold_percentage must be in (0, 100].")
            candidate_cols = [str(c) for c in X.columns if str(c) != self.target_column]
            n_rows = len(X)
            for col in candidate_cols:
                pct = (float(X[col].isna().sum()) / n_rows * 100.0) if n_rows > 0 else 0.0
                if pct > self.threshold_percentage:
                    self.columns_to_drop_.append(col)
            return self

        cols = self._resolve_columns(X)

        if self.operation == "add_missing_indicator":
            self.indicator_columns_ = cols
            return self

        for col in cols:
            series = X[col]
            detected_type, _ = detect_detailed_column_type(series)

            if self.operation in ("impute_mean", "impute_median"):
                if detected_type != "numerical" and not pd.api.types.is_numeric_dtype(series):
                    raise PreprocessingCompatibilityError(
                        f"{self.operation} requires numerical column, got '{col}' ({detected_type})."
                    )
                numeric = pd.to_numeric(series, errors="coerce")
                finite = numeric[np.isfinite(numeric)]
                if finite.empty:
                    self.fill_values_[col] = 0.0
                    self.warnings_.append(
                        f"Column '{col}' had no finite training values; fallback fill value 0.0 used."
                    )
                elif self.operation == "impute_mean":
                    self.fill_values_[col] = float(finite.mean())
                else:
                    self.fill_values_[col] = float(finite.median())

            elif self.operation == "impute_most_frequent":
                non_null = series.dropna()
                if non_null.empty:
                    fallback = 0.0 if detected_type == "numerical" else "missing"
                    self.fill_values_[col] = fallback
                    self.warnings_.append(
                        f"Column '{col}' was entirely missing in training data; fallback '{fallback}' used."
                    )
                else:
                    mode_series = non_null.mode()
                    self.fill_values_[col] = (
                        mode_series.iloc[0] if not mode_series.empty else non_null.iloc[0]
                    )

            elif self.operation == "impute_constant":
                if self.fill_value is None:
                    raise PreprocessingConfigError(
                        "impute_constant requires a non-null fill_value."
                    )
                if detected_type == "numerical":
                    try:
                        val = float(self.fill_value)
                    except (TypeError, ValueError) as exc:
                        raise PreprocessingDomainError(
                            f"Constant fill value {self.fill_value!r} is not valid for numerical column '{col}'."
                        ) from exc
                    if not np.isfinite(val):
                        raise PreprocessingDomainError(
                            f"Constant fill value for '{col}' must be finite."
                        )
                    self.fill_values_[col] = val
                else:
                    self.fill_values_[col] = self.fill_value
            else:
                raise PreprocessingConfigError(
                    f"Unsupported missing value operation '{self.operation}'."
                )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingCompatibilityError("MissingValueImputer expects a pandas DataFrame.")
        out = X.copy()

        if self.operation == "preserve_missing":
            return out

        if self.operation == "drop_missing_columns":
            drop_existing = [c for c in self.columns_to_drop_ if c in out.columns]
            return out.drop(columns=drop_existing)

        if self.operation == "add_missing_indicator":
            for col in self.indicator_columns_:
                if col in out.columns:
                    out[f"{col}__was_missing"] = out[col].isna().astype(int)
            return out

        for col, fill_val in self.fill_values_.items():
            if col not in out.columns:
                continue
            if self.operation in ("impute_mean", "impute_median") or (
                self.operation == "impute_constant" and isinstance(fill_val, float)
            ):
                numeric = pd.to_numeric(out[col], errors="coerce")
                # Replace non-finite values with NaN before filling so no inf slips through.
                numeric = numeric.where(np.isfinite(numeric), np.nan)
                out[col] = numeric.fillna(fill_val)
            else:
                out[col] = out[col].fillna(fill_val)
        return out


def drop_missing_rows(
    df: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    target_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage A row-level helper: remove rows with missing values in feature columns."""
    original_rows = int(len(df))
    if columns:
        if target_column and target_column in columns:
            raise PreprocessingCompatibilityError(
                f"Use drop_missing_target rather than drop_missing_rows for target '{target_column}'."
            )
        missing_cols = [c for c in columns if c not in df.columns]
        if missing_cols:
            raise PreprocessingCompatibilityError(
                f"Column(s) not found: {', '.join(missing_cols)}."
            )
        subset = list(columns)
    else:
        subset = [str(c) for c in df.columns if str(c) != target_column]

    cleaned = df.dropna(subset=subset).copy() if subset else df.copy()
    remaining_rows = int(len(cleaned))
    removed_rows = original_rows - remaining_rows
    return cleaned, {
        "operation": "drop_missing_rows",
        "columns_checked": subset,
        "original_row_count": original_rows,
        "removed_row_count": removed_rows,
        "remaining_row_count": remaining_rows,
        "removed_percentage": round((removed_rows / original_rows) * 100.0, 2)
        if original_rows > 0
        else 0.0,
    }


def drop_missing_target_rows(
    df: pd.DataFrame,
    target_column: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage A row-level helper: remove rows where the protected target column is missing."""
    if target_column not in df.columns:
        raise PreprocessingCompatibilityError(f"Target column '{target_column}' not found.")
    original_rows = int(len(df))
    cleaned = df.loc[df[target_column].notna()].copy()
    remaining_rows = int(len(cleaned))
    removed_rows = original_rows - remaining_rows
    return cleaned, {
        "operation": "drop_missing_target",
        "target_column": target_column,
        "original_row_count": original_rows,
        "removed_row_count": removed_rows,
        "remaining_row_count": remaining_rows,
        "removed_percentage": round((removed_rows / original_rows) * 100.0, 2)
        if original_rows > 0
        else 0.0,
    }


def estimate_missing_impact(
    df: pd.DataFrame,
    *,
    operation: str,
    columns: list[str] | None = None,
    threshold_percentage: float = 50.0,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Non-destructively report expected impact before applying missing-value removals."""
    if operation == "drop_missing_rows":
        _, report = drop_missing_rows(df, columns=columns, target_column=target_column)
        return report
    if operation == "drop_missing_target":
        if not target_column:
            raise PreprocessingConfigError("target_column is required for drop_missing_target.")
        _, report = drop_missing_target_rows(df, target_column)
        return report
    if operation == "drop_missing_columns":
        imp = MissingValueImputer(
            operation="drop_missing_columns",
            threshold_percentage=threshold_percentage,
            target_column=target_column,
        ).fit(df)
        return {
            "operation": "drop_missing_columns",
            "threshold_percentage": threshold_percentage,
            "columns_to_drop": list(imp.columns_to_drop_),
            "dropped_column_count": len(imp.columns_to_drop_),
        }
    return {"operation": operation, "affected_columns": columns or []}
