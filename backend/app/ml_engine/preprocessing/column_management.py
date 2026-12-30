"""Configurable column management: include, exclude, rename, type conversion, and ID detection."""

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
    PreprocessingDomainError,
)

_TRUE_STRINGS = frozenset({"true", "1", "yes", "y", "t"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "n", "f"})


def _parse_boolean_value(val: Any) -> tuple[bool | None, bool]:
    """Return `(parsed_bool_or_None, is_valid)`."""
    if pd.isna(val):
        return None, True
    if isinstance(val, bool):
        return val, True
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(int(val)), True
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _TRUE_STRINGS:
            return True, True
        if low in _FALSE_STRINGS:
            return False, True
    return None, False


class ColumnManagerTransformer(BaseEstimator, TransformerMixin):
    """Deterministic column inclusion, exclusion, renaming, and validated type conversion."""

    def __init__(
        self,
        operation: str,
        columns: list[str] | None = None,
        *,
        mapping: dict[str, str] | None = None,
        target_type: str | None = None,
        on_error: str = "raise",
        target_column: str | None = None,
    ) -> None:
        self.operation = operation
        self.columns = columns or []
        self.mapping = mapping or {}
        self.target_type = target_type
        self.on_error = on_error
        self.target_column = target_column

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ColumnManagerTransformer":
        del y
        self.conversion_failures_: dict[str, int] = {}
        self.warnings_: list[str] = []
        self.original_mapping_: dict[str, str] = {str(c): str(c) for c in X.columns}

        if self.operation == "include_columns":
            if not self.columns:
                raise PreprocessingConfigError("include_columns requires at least one column.")
            missing = [c for c in self.columns if c not in X.columns]
            if missing:
                raise PreprocessingCompatibilityError(
                    f"include_columns references missing column(s): {', '.join(missing)}."
                )
        elif self.operation == "exclude_columns":
            if self.target_column and self.target_column in self.columns:
                raise PreprocessingCompatibilityError(
                    f"Cannot exclude protected target column '{self.target_column}'."
                )
            missing = [c for c in self.columns if c not in X.columns]
            if missing:
                raise PreprocessingCompatibilityError(
                    f"exclude_columns references missing column(s): {', '.join(missing)}."
                )
        elif self.operation == "rename_columns":
            if not self.mapping:
                raise PreprocessingConfigError("rename_columns requires a non-empty mapping.")
            for old, new in self.mapping.items():
                if old == self.target_column or new == self.target_column:
                    raise PreprocessingCompatibilityError(
                        f"Cannot rename protected target column '{self.target_column}'."
                    )
                if old not in X.columns:
                    raise PreprocessingCompatibilityError(
                        f"rename_columns references missing column '{old}'."
                    )
                if not isinstance(new, str) or not new.strip():
                    raise PreprocessingConfigError("New column names must be non-empty strings.")
            resulting = [self.mapping.get(str(c), str(c)) for c in X.columns]
            if len(set(resulting)) != len(resulting):
                raise PreprocessingConfigError(
                    "rename_columns would create duplicate output column names."
                )
            self.original_mapping_ = {str(c): self.mapping.get(str(c), str(c)) for c in X.columns}
        elif self.operation == "convert_type":
            if self.target_type not in ("numerical", "categorical", "boolean", "datetime", "text"):
                raise PreprocessingConfigError(
                    f"Unsupported target_type '{self.target_type}' for convert_type."
                )
            if self.on_error not in ("raise", "coerce"):
                raise PreprocessingConfigError("on_error must be 'raise' or 'coerce'.")
            if self.target_column and self.target_column in self.columns:
                raise PreprocessingCompatibilityError(
                    f"Cannot convert protected target column '{self.target_column}'."
                )
            missing = [c for c in self.columns if c not in X.columns]
            if missing:
                raise PreprocessingCompatibilityError(
                    f"convert_type references missing column(s): {', '.join(missing)}."
                )
        else:
            raise PreprocessingConfigError(f"Unsupported column operation '{self.operation}'.")

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        self.conversion_failures_ = {}

        if self.operation == "include_columns":
            keep = [c for c in self.columns if c in out.columns]
            if (
                self.target_column
                and self.target_column in out.columns
                and self.target_column not in keep
            ):
                keep.append(self.target_column)
            return out[keep].copy()

        if self.operation == "exclude_columns":
            drop_cols = [c for c in self.columns if c in out.columns and c != self.target_column]
            return out.drop(columns=drop_cols)

        if self.operation == "rename_columns":
            return out.rename(columns=self.mapping)

        if self.operation == "convert_type":
            for col in self.columns:
                if col not in out.columns:
                    continue
                series = out[col]
                non_null_mask = series.notna()

                if self.target_type == "numerical":
                    converted = pd.to_numeric(series, errors="coerce")
                    failed = int((non_null_mask & converted.isna()).sum())
                    if failed > 0:
                        self.conversion_failures_[col] = failed
                        if self.on_error == "raise":
                            raise PreprocessingDomainError(
                                f"Failed to convert {failed} value(s) in '{col}' to numerical. "
                                "Use on_error='coerce' only if converting invalid entries to null is intended."
                            )
                        self.warnings_.append(
                            f"Coerced {failed} invalid value(s) in '{col}' to missing during numerical conversion."
                        )
                    out[col] = converted

                elif self.target_type == "datetime":
                    converted = pd.to_datetime(series, format="mixed", errors="coerce")
                    failed = int((non_null_mask & converted.isna()).sum())
                    if failed > 0:
                        self.conversion_failures_[col] = failed
                        if self.on_error == "raise":
                            raise PreprocessingDomainError(
                                f"Failed to convert {failed} value(s) in '{col}' to datetime."
                            )
                        self.warnings_.append(
                            f"Coerced {failed} invalid value(s) in '{col}' to missing during datetime conversion."
                        )
                    out[col] = converted

                elif self.target_type == "boolean":
                    parsed_vals: list[bool | None] = []
                    failed = 0
                    for v in series.tolist():
                        val, ok = _parse_boolean_value(v)
                        if not ok:
                            failed += 1
                        parsed_vals.append(val)
                    if failed > 0:
                        self.conversion_failures_[col] = failed
                        if self.on_error == "raise":
                            raise PreprocessingDomainError(
                                f"Failed to convert {failed} value(s) in '{col}' to boolean."
                            )
                        self.warnings_.append(
                            f"Coerced {failed} invalid value(s) in '{col}' to missing during boolean conversion."
                        )
                    out[col] = pd.Series(parsed_vals, index=out.index, dtype="boolean")

                elif self.target_type == "categorical":
                    out[col] = series.astype("category")

                elif self.target_type == "text":
                    out[col] = series.where(series.isna(), series.astype(str))

            return out

        return out


def detect_identifier_candidates(
    df: pd.DataFrame,
    *,
    target_column: str | None = None,
) -> list[dict[str, Any]]:
    """Read-only advisory detector for potential identifier columns (never removes them)."""
    candidates: list[dict[str, Any]] = []
    n_rows = len(df)
    if n_rows < 10:
        return candidates

    for idx, raw_col in enumerate(df.columns):
        col = str(raw_col)
        if col == target_column:
            continue
        series = df.iloc[:, idx]
        non_null = series.dropna()
        n_valid = len(non_null)
        if n_valid < 10:
            continue
        n_unique = int(non_null.nunique())
        unique_ratio = n_unique / n_valid
        detected_type, _ = detect_detailed_column_type(series)
        lower_name = col.lower()
        name_hint = (
            lower_name == "id"
            or lower_name.endswith("_id")
            or lower_name.startswith("id_")
            or "uuid" in lower_name
            or "identifier" in lower_name
        )

        if unique_ratio >= 0.95 and (
            name_hint
            or detected_type in ("categorical", "text")
            or pd.api.types.is_integer_dtype(series)
        ):
            candidates.append(
                {
                    "column": col,
                    "detected_type": detected_type,
                    "unique_count": n_unique,
                    "valid_count": n_valid,
                    "unique_ratio": round(unique_ratio, 4),
                    "name_matches_id_pattern": name_hint,
                    "recommendation": (
                        "Column values are nearly unique per row and may represent an identifier; "
                        "review and exclude manually if it carries no predictive signal."
                    ),
                }
            )
    return candidates
