"""Reusable scikit-learn preprocessing pipeline builder with strict Stage A/B/C separation.

- Stage A (`prepare_training_rows`): Row-level dataset preparation (duplicates,
  missing-row/missing-target drops, optional training-only outlier row filtering).
  Applied jointly to `(X, y)` on training data ONLY so `X` and `y` never misalign
  and validation/test/inference rows are never silently dropped.
- Stage B & C (`TabularPreprocessor` / `sklearn.pipeline.Pipeline`): Deterministic
  column management, feature engineering, and training-fitted learnable transforms
  (imputation, clipping, encoding, power transforms, scaling) safe for inference.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from app.ml_engine.preprocessing.column_management import ColumnManagerTransformer
from app.ml_engine.preprocessing.common import (
    MAX_GENERATED_FEATURES,
    ROW_LEVEL_OPERATIONS,
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
    PreprocessingDomainError,
)
from app.ml_engine.preprocessing.config import (
    OPERATION_CATALOG,
    PreprocessingConfig,
    PreprocessingStepConfig,
    validate_preprocessing_config,
)
from app.ml_engine.preprocessing.duplicates import apply_duplicate_handling
from app.ml_engine.preprocessing.encoding import CategoricalEncoderTransformer
from app.ml_engine.preprocessing.feature_engineering import FeatureEngineeringTransformer
from app.ml_engine.preprocessing.missing_values import (
    MissingValueImputer,
    drop_missing_rows,
    drop_missing_target_rows,
)
from app.ml_engine.preprocessing.outliers import OutlierTreatmentTransformer, remove_outlier_rows
from app.ml_engine.preprocessing.scaling import NumericalScalerTransformer
from app.ml_engine.preprocessing.transformations import NumericalTransformTransformer


class _InitialFeatureSelector(BaseEstimator, TransformerMixin):
    """Applies top-level selected_features / excluded_features and protects target_column."""

    def __init__(
        self,
        selected_features: list[str],
        excluded_features: list[str],
        target_column: str | None = None,
    ) -> None:
        self.selected_features = selected_features
        self.excluded_features = excluded_features
        self.target_column = target_column

    def fit(self, X: pd.DataFrame, y: Any = None) -> "_InitialFeatureSelector":
        del y
        all_cols = [str(c) for c in X.columns]
        if self.selected_features:
            missing = [c for c in self.selected_features if c not in all_cols]
            if missing:
                raise PreprocessingCompatibilityError(
                    f"Selected feature(s) missing from input: {', '.join(missing)}."
                )
            self.input_feature_names_ = [
                c for c in self.selected_features if c != self.target_column
            ]
        else:
            excluded = set(self.excluded_features)
            self.input_feature_names_ = [
                c for c in all_cols if c not in excluded and c != self.target_column
            ]
        if not self.input_feature_names_:
            raise PreprocessingConfigError("No active feature columns remain after selection.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.input_feature_names_ if c not in X.columns]
        if missing:
            raise PreprocessingCompatibilityError(
                f"Input data is missing required feature column(s): {', '.join(missing)}."
            )
        return X[self.input_feature_names_].copy()


def _build_step_transformer(
    step: PreprocessingStepConfig,
    target_column: str | None,
) -> BaseEstimator:
    op = step.operation
    cols = list(step.columns)
    p = step.params

    if step.category == "column_management":
        return ColumnManagerTransformer(
            operation=op,
            columns=cols,
            mapping=p.get("mapping"),
            target_type=p.get("target_type"),
            on_error=str(p.get("on_error", "raise")),
            target_column=target_column,
        )
    if step.category == "missing_values":
        return MissingValueImputer(
            operation=op,
            columns=cols,
            fill_value=p.get("fill_value"),
            threshold_percentage=float(p.get("threshold_percentage", 50.0)),
            target_column=target_column,
        )
    if step.category == "outliers":
        return OutlierTreatmentTransformer(
            operation=op,
            columns=cols,
            multiplier=float(p.get("multiplier", 1.5)),
            threshold=float(p.get("threshold", 3.0)),
            lower=p.get("lower"),
            upper=p.get("upper"),
            target_column=target_column,
        )
    if step.category == "feature_engineering":
        return FeatureEngineeringTransformer(
            operation=op,
            columns=cols,
            params=p,
            target_column=target_column,
        )
    if step.category == "transformations":
        return NumericalTransformTransformer(
            operation=op,
            columns=cols,
            shift=float(p.get("shift", 0.0)),
            lower=p.get("lower"),
            upper=p.get("upper"),
            target_column=target_column,
        )
    if step.category == "encoding":
        return CategoricalEncoderTransformer(
            operation=op,
            columns=cols,
            max_categories=int(p.get("max_categories", 20)),
            handle_unknown=str(p.get("handle_unknown", "ignore")),
            drop=p.get("drop"),
            categories=p.get("categories"),
            unknown_value=int(p.get("unknown_value", -1)),
            target_column=target_column,
        )
    if step.category == "scaling":
        return NumericalScalerTransformer(
            operation=op,
            columns=cols,
            feature_range=p.get("feature_range", (0.0, 1.0)),
            target_column=target_column,
        )
    raise PreprocessingConfigError(f"Cannot build transformer for step '{step.id}' ({op}).")


def prepare_training_rows(
    df: pd.DataFrame,
    config: PreprocessingConfig,
) -> tuple[pd.DataFrame, pd.Series | None, list[dict[str, Any]]]:
    """Execute Stage A row-level preparation jointly on `(X, y)` for training data only.

    Returns `(X_prepared, y_prepared, row_history)`. Original `df` is never mutated.
    """
    working = df.copy()
    history: list[dict[str, Any]] = []

    for step in config.steps:
        if not step.enabled or step.operation not in ROW_LEVEL_OPERATIONS:
            continue

        op = step.operation
        p = step.params
        if op == "drop_duplicates":
            working, rep = apply_duplicate_handling(
                working,
                operation="drop_duplicates",
                subset=step.columns or None,
                keep=p.get("keep", "first"),
            )
            history.append({"step_id": step.id, **rep})
        elif op == "drop_missing_rows":
            working, rep = drop_missing_rows(
                working,
                columns=step.columns or None,
                target_column=config.target_column,
            )
            history.append({"step_id": step.id, **rep})
        elif op == "drop_missing_target":
            if not config.target_column:
                raise PreprocessingConfigError("drop_missing_target requires target_column.")
            working, rep = drop_missing_target_rows(working, config.target_column)
            history.append({"step_id": step.id, **rep})
        elif op == "remove_outlier_rows":
            method = str(p.get("method", "iqr"))
            default_thresh = 1.5 if method == "iqr" else 3.0
            working, rep = remove_outlier_rows(
                working,
                columns=step.columns,
                method=method,
                threshold=float(p.get("threshold", default_thresh)),
                target_column=config.target_column,
            )
            history.append({"step_id": step.id, **rep})

    if config.target_column and config.target_column in working.columns:
        y_prepared: pd.Series | None = working[config.target_column].copy()
        X_prepared = working.drop(columns=[config.target_column]).copy()
    else:
        y_prepared = None
        X_prepared = working.copy()

    return X_prepared, y_prepared, history


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Reusable, leakage-safe scikit-learn feature preprocessing pipeline wrapper.

    Contract for future ML training & cross-validation:
    - `build()`: constructs a fresh unfitted `sklearn.pipeline.Pipeline`
    - `fit(X_train, y_train=None)`: fits feature transformers strictly on training data
    - `transform(X)`: validates schema and transforms new/validation/test data without refitting
    - `fit_transform(X_train, y_train=None)`: convenience fit + transform on training data
    - `get_feature_names_out()`: deterministic output column names after fitting
    """

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        self.pipeline_: Pipeline | None = None
        self.input_features_: list[str] = []
        self.output_features_: list[str] = []
        self.warnings_: list[str] = []
        self.feature_provenance_: dict[str, list[str]] = {}

    def build(self) -> Pipeline:
        """Construct a fresh, unfitted scikit-learn `Pipeline` of inference-compatible steps."""
        steps: list[tuple[str, BaseEstimator]] = [
            (
                "initial_feature_selector",
                _InitialFeatureSelector(
                    selected_features=list(self.config.selected_features),
                    excluded_features=list(self.config.excluded_features),
                    target_column=self.config.target_column,
                ),
            )
        ]

        for idx, step in enumerate(self.config.steps):
            if not step.enabled:
                continue
            if step.operation in ROW_LEVEL_OPERATIONS or step.operation == "preserve_duplicates":
                continue
            transformer = _build_step_transformer(step, self.config.target_column)
            safe_step_id = step.id.replace("__", "_")
            steps.append((f"step_{idx}_{safe_step_id}", transformer))

        self.pipeline_ = Pipeline(steps=steps)
        return self.pipeline_

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TabularPreprocessor":
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingCompatibilityError(
                "TabularPreprocessor requires a pandas DataFrame."
            )

        # Validate configuration against input schema (if target is absent in X, pass a copy without error).
        validation_df = X.copy()
        if (
            self.config.target_column
            and self.config.target_column not in validation_df.columns
            and y is not None
        ):
            validation_df[self.config.target_column] = y
        if self.config.target_column and self.config.target_column in validation_df.columns:
            validation = validate_preprocessing_config(self.config, validation_df)
            if not validation["valid"]:
                first_msg = validation["errors"][0]["message"]
                raise PreprocessingConfigError(f"Invalid preprocessing configuration: {first_msg}")

        pipe = self.build()
        transformed = pipe.fit_transform(X, y)

        if len(transformed.columns) > MAX_GENERATED_FEATURES:
            raise PreprocessingConfigError(
                f"Pipeline generated {len(transformed.columns)} features, exceeding limit "
                f"({MAX_GENERATED_FEATURES})."
            )

        selector = pipe.named_steps["initial_feature_selector"]
        self.input_features_ = list(selector.input_feature_names_)
        self.output_features_ = [str(c) for c in transformed.columns]
        self.warnings_ = []
        self.feature_provenance_ = {}

        for _, transformer in pipe.steps:
            step_warnings = getattr(transformer, "warnings_", None)
            if step_warnings:
                self.warnings_.extend(step_warnings)
            src_map = getattr(transformer, "source_mapping_", None)
            if isinstance(src_map, dict):
                for src, outs in src_map.items():
                    self.feature_provenance_.setdefault(src, []).extend(outs)

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.pipeline_ is None:
            raise PreprocessingConfigError("TabularPreprocessor must be fitted before transform().")
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingCompatibilityError(
                "TabularPreprocessor requires a pandas DataFrame."
            )

        missing = [c for c in self.input_features_ if c not in X.columns]
        if missing:
            raise PreprocessingCompatibilityError(
                f"Input data is missing required feature column(s): {', '.join(missing)}."
            )

        transformed = self.pipeline_.transform(X)

        # Ensure deterministic output column ordering and check for unexpected +/-Infinity.
        transformed = transformed.reindex(columns=self.output_features_)
        for col in transformed.columns:
            series = transformed[col]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                vals = series.to_numpy(dtype=float, copy=False)
                if np.any(np.isinf(vals)):
                    raise PreprocessingDomainError(
                        f"Transformed column '{col}' contains unexpected infinite values."
                    )

        return transformed

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        del fit_params
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self) -> list[str]:
        return list(self.output_features_)

    def get_inference_contract(self) -> dict[str, Any]:
        """Describe row-level vs inference-compatible steps for future ML integration."""
        row_steps = []
        inference_steps = []
        for step in self.config.steps:
            if not step.enabled:
                continue
            spec = OPERATION_CATALOG[step.operation]
            entry = {
                "step_id": step.id,
                "category": step.category,
                "operation": step.operation,
                "columns": step.columns,
                "is_learned": spec.is_learned,
                "inference_compatible": spec.inference_compatible,
            }
            if spec.is_row_level:
                row_steps.append(entry)
            else:
                inference_steps.append(entry)
        return {
            "required_input_features": list(self.input_features_),
            "output_features": list(self.output_features_),
            "protected_target_column": self.config.target_column,
            "stage_a_row_level_steps": row_steps,
            "stage_bc_inference_steps": inference_steps,
        }


def build_preprocessing_pipeline(config: PreprocessingConfig) -> TabularPreprocessor:
    """Factory creating a fresh, unfitted `TabularPreprocessor` for training or CV folds."""
    preprocessor = TabularPreprocessor(config)
    preprocessor.build()
    return preprocessor
