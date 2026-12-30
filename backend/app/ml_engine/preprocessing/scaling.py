"""Leakage-safe numerical feature scaling (Standard, MinMax, Robust, MaxAbs, No Scaling)."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
)

SCALING_GUIDANCE: dict[str, str] = {
    "when_helpful": (
        "Scaling is generally helpful for distance-based models (such as K-Nearest Neighbors), "
        "Support Vector Machines, regularized linear models (Ridge/Logistic Regression), and "
        "gradient-based optimization where feature magnitudes affect step sizes or penalties."
    ),
    "when_often_unnecessary": (
        "Tree-based models (Decision Trees, Random Forests, Gradient Boosting) split on "
        "feature thresholds and typically do not require scaling. Scaling does not guarantee "
        "better predictive performance for every model."
    ),
    "leakage_rule": (
        "All scaling statistics (mean, std, min, max, median, IQR) must be fitted exclusively "
        "on training data and applied unchanged to validation, test, and prediction data."
    ),
}


class NumericalScalerTransformer(BaseEstimator, TransformerMixin):
    """Leakage-safe DataFrame wrapper around scikit-learn numerical scalers."""

    def __init__(
        self,
        operation: str,
        columns: list[str],
        *,
        feature_range: tuple[float, float] | list[float] = (0.0, 1.0),
        target_column: str | None = None,
    ) -> None:
        self.operation = operation
        self.columns = columns
        self.feature_range = feature_range
        self.target_column = target_column

    def _validate_columns(self, X: pd.DataFrame) -> list[str]:
        if self.target_column and self.target_column in self.columns:
            raise PreprocessingCompatibilityError(
                f"Protected target column '{self.target_column}' cannot be scaled as an input feature."
            )
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise PreprocessingCompatibilityError(
                f"Scaling column(s) not found in DataFrame: {', '.join(missing)}."
            )
        return list(self.columns)

    def _to_clean_numeric_array(self, X: pd.DataFrame, cols: list[str]) -> np.ndarray:
        frame = pd.DataFrame(
            {col: pd.to_numeric(X[col], errors="coerce") for col in cols},
            index=X.index,
        )
        arr = frame.to_numpy(dtype=float, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NumericalScalerTransformer":
        del y
        cols = self._validate_columns(X)
        self.input_columns_: list[str] = cols
        self.warnings_: list[str] = []

        if self.operation == "no_scaling":
            self.scaler_ = None
            return self

        arr = self._to_clean_numeric_array(X, cols)
        for idx, col in enumerate(cols):
            col_vals = arr[:, idx]
            valid = col_vals[np.isfinite(col_vals)]
            if valid.size == 0:
                self.warnings_.append(f"Column '{col}' has no finite training values.")
            elif float(np.nanmin(valid)) == float(np.nanmax(valid)):
                self.warnings_.append(
                    f"Column '{col}' is constant in training data; scaling maps it safely without NaN/Inf."
                )

        if self.operation == "standard_scale":
            self.scaler_ = StandardScaler()
        elif self.operation == "minmax_scale":
            lo, hi = float(self.feature_range[0]), float(self.feature_range[1])
            if lo >= hi:
                raise PreprocessingConfigError("minmax_scale feature_range must satisfy min < max.")
            self.scaler_ = MinMaxScaler(feature_range=(lo, hi))
        elif self.operation == "robust_scale":
            self.scaler_ = RobustScaler()
        elif self.operation == "maxabs_scale":
            self.scaler_ = MaxAbsScaler()
        else:
            raise PreprocessingConfigError(f"Unsupported scaling operation '{self.operation}'.")

        self.scaler_.fit(arr)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self.operation == "no_scaling" or self.scaler_ is None:
            return out

        arr = self._to_clean_numeric_array(out, self.input_columns_)
        scaled = self.scaler_.transform(arr)
        for idx, col in enumerate(self.input_columns_):
            out[col] = scaled[:, idx]
        return out
