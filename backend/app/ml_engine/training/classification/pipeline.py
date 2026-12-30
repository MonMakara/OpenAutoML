"""Leakage-safe classification training pipeline integrating M4 TabularPreprocessor."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml_engine.preprocessing.common import MAX_GENERATED_FEATURES
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.preprocessing.pipeline_builder import (
    TabularPreprocessor,
    build_preprocessing_pipeline,
    prepare_training_rows,
)
from app.ml_engine.training.exceptions import TrainingCompatibilityError, TrainingExecutionError
from app.ml_engine.training.registry import ModelSpec

MAX_DENSE_MATRIX_CELLS = 5_000_000


def _split_numeric_and_non_numeric(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    num_cols: list[str] = []
    other_cols: list[str] = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            num_cols.append(str(col))
        elif pd.api.types.is_numeric_dtype(series):
            num_cols.append(str(col))
        else:
            other_cols.append(str(col))
    return num_cols, other_cols


def _coerce_bool_to_float(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype(float)
    return out


class ClassificationTrainingPipeline:
    """Leakage-safe fitted pipeline combining M4 preprocessing, model adapter, and classifier.

    Strict execution order during `fit()`:
      1. Training-only Stage A row operations (via `prepare_training_rows`, keeping X & y aligned).
      2. Fit & transform M4 `TabularPreprocessor` strictly on training features (target excluded).
      3. Fit & transform explicit model-compatibility adapter strictly on training features
         (imputing residual NaNs for estimators that reject missing values, encoding residual
         non-numeric columns with `OneHotEncoder(handle_unknown="ignore")`, and guarding sparse/dense).
      4. Optional training-only resampling hook (never invoked during `transform`/`predict`).
      5. Fit the allowlisted classification estimator.
    """

    def __init__(
        self,
        *,
        estimator: Any,
        model_spec: ModelSpec,
        selected_features: list[str],
        target_column: str,
        preprocessing_config: PreprocessingConfig | None = None,
    ) -> None:
        self.estimator = estimator
        self.model_spec = model_spec
        self.selected_features = list(selected_features)
        self.target_column = target_column
        self.preprocessing_config = (
            preprocessing_config.model_copy(deep=True) if preprocessing_config is not None else None
        )

        self.user_preprocessor_: TabularPreprocessor | None = None
        self.model_adapter_: ColumnTransformer | None = None
        self.input_features_: list[str] = list(selected_features)
        self.post_user_features_: list[str] = []
        self.output_features_: list[str] = []
        self.output_is_sparse_: bool = False
        self.applied_adjustments_: list[str] = []
        self.warnings_: list[str] = []
        self.training_rows_before_prep_: int = 0
        self.training_rows_after_prep_: int = 0
        self.training_rows_after_resampling_: int = 0
        self.resampling_summary_: dict[str, Any] | None = None

    def _select_input_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TrainingCompatibilityError("Classification pipeline requires a pandas DataFrame.")
        if self.target_column in self.selected_features:
            raise TrainingCompatibilityError(
                f"Target column '{self.target_column}' must never be included as an input feature."
            )
        missing = [c for c in self.selected_features if c not in X.columns]
        if missing:
            raise TrainingCompatibilityError(
                f"Input data is missing required feature column(s): {', '.join(missing)}."
            )
        return X[self.selected_features].copy()

    def _build_model_adapter(
        self,
        X_mid: pd.DataFrame,
        *,
        user_already_scaled: bool,
    ) -> tuple[ColumnTransformer | None, bool]:
        num_cols, other_cols = _split_numeric_and_non_numeric(X_mid)
        has_num_missing = bool(X_mid[num_cols].isna().any().any()) if num_cols else False
        needs_num_impute = has_num_missing and not self.model_spec.supports_missing_values
        needs_cat_encode = len(other_cols) > 0
        needs_scaling = (
            self.model_spec.scaling_recommended
            and not user_already_scaled
            and len(num_cols) > 0
            and not self.model_spec.is_baseline
        )

        if not (needs_num_impute or needs_cat_encode or needs_scaling):
            return None, False

        transformers: list[tuple[str, Any, list[str]]] = []

        if num_cols:
            num_steps: list[tuple[str, Any]] = []
            if needs_num_impute or needs_scaling:
                # Impute before scaling so StandardScaler never emits NaNs on models that forbid them.
                num_steps.append(("impute", SimpleImputer(strategy="median")))
                if needs_num_impute:
                    self.applied_adjustments_.append(
                        f"Applied training-only median imputation on {len(num_cols)} numerical "
                        f"column(s) required by '{self.model_spec.display_name}'."
                    )
            if needs_scaling:
                num_steps.append(("scale", StandardScaler()))
                self.applied_adjustments_.append(
                    f"Applied training-only StandardScaler on {len(num_cols)} numerical column(s) "
                    f"recommended for '{self.model_spec.display_name}'."
                )
            if num_steps:
                transformers.append(("num", Pipeline(num_steps), num_cols))
            else:
                transformers.append(("num", "passthrough", num_cols))

        use_sparse = False
        if other_cols:
            est_categories = sum(int(X_mid[c].nunique(dropna=True)) for c in other_cols)
            est_total_cols = len(num_cols) + est_categories
            if est_total_cols > MAX_GENERATED_FEATURES:
                raise TrainingCompatibilityError(
                    f"Model-compatibility one-hot encoding would generate ~{est_total_cols} "
                    f"features, exceeding the safety limit ({MAX_GENERATED_FEATURES}). "
                    "Configure preprocessing (e.g. rare category grouping or ordinal encoding) first."
                )
            use_sparse = self.model_spec.supports_sparse_input and est_categories >= 20
            if not use_sparse and (len(X_mid) * max(est_total_cols, 1)) > MAX_DENSE_MATRIX_CELLS:
                raise TrainingCompatibilityError(
                    f"Model '{self.model_spec.display_name}' requires dense input, but encoding "
                    f"would allocate ~{len(X_mid) * est_total_cols:,} dense cells "
                    f"(limit {MAX_DENSE_MATRIX_CELLS:,})."
                )
            cat_pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=use_sparse,
                            dtype=float,
                        ),
                    ),
                ]
            )
            transformers.append(("cat", cat_pipe, other_cols))
            self.applied_adjustments_.append(
                f"Applied training-only OneHotEncoder(handle_unknown='ignore') on "
                f"{len(other_cols)} non-numeric column(s) for estimator compatibility."
            )

        adapter = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.3 if use_sparse else 0.0,
        )
        return adapter, use_sparse

    def _validate_matrix_for_estimator(self, matrix: Any) -> Any:
        if sparse.issparse(matrix):
            if not self.model_spec.supports_sparse_input:
                n_cells = int(matrix.shape[0]) * int(matrix.shape[1])
                if n_cells > MAX_DENSE_MATRIX_CELLS:
                    raise TrainingCompatibilityError(
                        f"Refused to convert sparse feature matrix ({matrix.shape[0]}x{matrix.shape[1]}) "
                        f"to dense array for '{self.model_spec.display_name}'."
                    )
                matrix = matrix.toarray()
            return matrix

        arr = np.asarray(matrix, dtype=float)
        if np.any(np.isinf(arr)):
            raise TrainingCompatibilityError(
                "Transformed feature matrix contains non-finite (+/-Infinity) values."
            )
        if not self.model_spec.supports_missing_values and np.any(np.isnan(arr)):
            raise TrainingCompatibilityError(
                f"Transformed feature matrix still contains missing values, which "
                f"'{self.model_spec.display_name}' cannot accept."
            )
        return arr

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        *,
        resampler_fn: Callable[[Any, np.ndarray], tuple[Any, np.ndarray, dict[str, Any]]]
        | None = None,
    ) -> "ClassificationTrainingPipeline":
        """Fit preprocessing, optional training-only resampler, and estimator on training rows only."""
        X_in = self._select_input_frame(X_train)
        y_arr = np.asarray(y_train)
        if len(X_in) != len(y_arr):
            raise TrainingCompatibilityError(
                f"Feature rows ({len(X_in)}) and target length ({len(y_arr)}) are misaligned."
            )

        self.training_rows_before_prep_ = len(X_in)
        self.applied_adjustments_ = []
        self.warnings_ = []

        # 1. User-configured M4 preprocessing (Stage A row ops + Stage B/C learned transformers).
        user_already_scaled = False
        if self.preprocessing_config is not None:
            scoped_cfg = self.preprocessing_config.model_copy(
                deep=True,
                update={"target_column": self.target_column},
            )
            user_already_scaled = any(
                s.enabled and s.category == "scaling" and s.operation != "no_scaling"
                for s in scoped_cfg.steps
            )
            combined = X_in.copy()
            combined[self.target_column] = y_arr
            X_stage_a, y_stage_a, _row_reports = prepare_training_rows(combined, scoped_cfg)
            if y_stage_a is None:
                raise TrainingCompatibilityError(
                    f"Target column '{self.target_column}' was lost during Stage A preparation."
                )
            y_arr = y_stage_a.to_numpy()
            rows_removed = len(X_in) - len(X_stage_a)
            if rows_removed > 0:
                self.warnings_.append(
                    f"Training-only row operations removed {rows_removed} row(s) "
                    "while keeping validation/test partitions untouched."
                )
            self.user_preprocessor_ = build_preprocessing_pipeline(scoped_cfg).fit(X_stage_a, y_arr)
            X_mid = self.user_preprocessor_.transform(X_stage_a)
            self.warnings_.extend(self.user_preprocessor_.warnings_)
        else:
            X_mid = X_in.copy()

        self.training_rows_after_prep_ = len(X_mid)
        if len(X_mid) < 2:
            raise TrainingCompatibilityError(
                "Fewer than 2 training rows remain after preprocessing."
            )

        X_mid = _coerce_bool_to_float(X_mid)
        self.post_user_features_ = [str(c) for c in X_mid.columns]

        # Baseline DummyClassifier ignores feature values; avoid unnecessary OHE/scaling work.
        if self.model_spec.is_baseline:
            self.model_adapter_ = None
            X_mat = np.zeros((len(X_mid), 1), dtype=float)
            self.output_features_ = ["_baseline_dummy_feature"]
            self.output_is_sparse_ = False
            self.training_rows_after_resampling_ = int(X_mat.shape[0])
            self.estimator.fit(X_mat, y_arr)
            return self

        # 2. Explicit, recorded model-compatibility adapter (strictly fitted on training data).
        adapter, _ = self._build_model_adapter(X_mid, user_already_scaled=user_already_scaled)
        self.model_adapter_ = adapter
        if adapter is not None:
            X_mat = adapter.fit_transform(X_mid, y_arr)
            try:
                self.output_features_ = [str(n) for n in adapter.get_feature_names_out()]
            except Exception:
                self.output_features_ = [f"f_{i}" for i in range(X_mat.shape[1])]
        else:
            X_mat = X_mid.to_numpy(dtype=float, copy=True)
            self.output_features_ = list(self.post_user_features_)

        X_mat = self._validate_matrix_for_estimator(X_mat)
        self.output_is_sparse_ = bool(sparse.issparse(X_mat))

        # 3. Training-only resampling (NEVER applied to validation/test).
        if resampler_fn is not None:
            X_mat, y_arr, resamp_meta = resampler_fn(X_mat, y_arr)
            self.resampling_summary_ = resamp_meta
            X_mat = self._validate_matrix_for_estimator(X_mat)
        self.training_rows_after_resampling_ = int(X_mat.shape[0])

        # 4. Fit allowlisted classifier.
        try:
            self.estimator.fit(X_mat, y_arr)
        except Exception as exc:
            raise TrainingExecutionError(
                f"Estimator '{self.model_spec.display_name}' failed to fit: {exc}"
            ) from exc

        return self

    def transform_features(self, X: pd.DataFrame) -> Any:
        """Transform validation/test/inference features using training-fitted objects only."""
        X_in = self._select_input_frame(X)
        if self.model_spec.is_baseline:
            return np.zeros((len(X_in), 1), dtype=float)
        if self.user_preprocessor_ is not None:
            X_mid = self.user_preprocessor_.transform(X_in)
        else:
            X_mid = X_in.copy()
        X_mid = _coerce_bool_to_float(X_mid).reindex(columns=self.post_user_features_)

        if self.model_adapter_ is not None:
            X_mat = self.model_adapter_.transform(X_mid)
        else:
            X_mat = X_mid.to_numpy(dtype=float, copy=True)
        return self._validate_matrix_for_estimator(X_mat)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_mat = self.transform_features(X)
        return np.asarray(self.estimator.predict(X_mat))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray | None:
        if not hasattr(self.estimator, "predict_proba"):
            return None
        if getattr(self.estimator, "probability", True) is False:
            return None
        X_mat = self.transform_features(X)
        return np.asarray(self.estimator.predict_proba(X_mat), dtype=float)

    def decision_function(self, X: pd.DataFrame) -> np.ndarray | None:
        if not hasattr(self.estimator, "decision_function"):
            return None
        X_mat = self.transform_features(X)
        return np.asarray(self.estimator.decision_function(X_mat), dtype=float)
