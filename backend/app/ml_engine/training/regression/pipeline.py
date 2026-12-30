"""Leakage-safe regression training pipeline integrating M4 TabularPreprocessor."""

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
from app.ml_engine.training.classification.pipeline import (
    MAX_DENSE_MATRIX_CELLS,
    _coerce_bool_to_float,
    _split_numeric_and_non_numeric,
)
from app.ml_engine.training.exceptions import TrainingCompatibilityError, TrainingExecutionError
from app.ml_engine.training.registry import ModelSpec


def _requires_dense_matrix(estimator: Any, model_spec: ModelSpec) -> bool:
    if not model_spec.supports_sparse_input:
        return True
    if model_spec.id == "linear_regression" and bool(getattr(estimator, "positive", False)):
        return True
    if model_spec.id == "ridge_regressor" and getattr(estimator, "solver", "auto") in (
        "svd",
        "cholesky",
    ):
        return True
    return False


class RegressionTrainingPipeline:
    """Leakage-safe fitted pipeline combining M4 preprocessing, model adapter, and regressor.

    Never applies classification label encoding or class-imbalance resampling.
    Always returns predictions in original target units.
    """

    def __init__(
        self,
        *,
        estimator: Any,
        model_spec: ModelSpec,
        selected_features: list[str],
        target_column: str,
        preprocessing_config: PreprocessingConfig | None = None,
        imbalance_strategy: str = "none",
    ) -> None:
        if imbalance_strategy != "none":
            raise TrainingCompatibilityError(
                f"Class imbalance strategy '{imbalance_strategy}' is incompatible with regression. "
                "Set imbalance strategy to 'none' for regression experiments."
            )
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

    def _select_input_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TrainingCompatibilityError("Regression pipeline requires a pandas DataFrame.")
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

        requires_dense = _requires_dense_matrix(self.estimator, self.model_spec)
        use_sparse = False
        if other_cols:
            est_categories = sum(int(X_mid[c].nunique(dropna=True)) for c in other_cols)
            est_total_cols = len(num_cols) + est_categories
            if est_total_cols > MAX_GENERATED_FEATURES:
                raise TrainingCompatibilityError(
                    f"Model-compatibility one-hot encoding would generate ~{est_total_cols} "
                    f"features, exceeding safety limit ({MAX_GENERATED_FEATURES})."
                )
            use_sparse = (not requires_dense) and est_categories >= 20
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
        requires_dense = _requires_dense_matrix(self.estimator, self.model_spec)
        if sparse.issparse(matrix):
            if requires_dense:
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

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> "RegressionTrainingPipeline":
        """Fit preprocessing, model adapter, and regressor strictly on training rows."""
        X_in = self._select_input_frame(X_train)
        y_arr = np.asarray(y_train, dtype=np.float64)
        if len(X_in) != len(y_arr):
            raise TrainingCompatibilityError(
                f"Feature rows ({len(X_in)}) and target length ({len(y_arr)}) are misaligned."
            )
        if not np.all(np.isfinite(y_arr)):
            raise TrainingCompatibilityError(
                "Regression training target contains non-finite values."
            )

        self.training_rows_before_prep_ = len(X_in)
        self.applied_adjustments_ = []
        self.warnings_ = []

        # Baseline DummyRegressor ignores X values; avoid unnecessary OHE/scaling work.
        if self.model_spec.is_baseline:
            self.user_preprocessor_ = None
            self.model_adapter_ = None
            self.training_rows_after_prep_ = len(X_in)
            self.output_features_ = ["_baseline_dummy_feature"]
            self.output_is_sparse_ = False
            X_mat = np.zeros((len(X_in), 1), dtype=float)
            self.estimator.fit(X_mat, y_arr)
            return self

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
            y_arr = y_stage_a.to_numpy(dtype=np.float64)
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

        try:
            self.estimator.fit(X_mat, y_arr)
        except Exception as exc:
            raise TrainingExecutionError(
                f"Regressor '{self.model_spec.display_name}' failed to fit: {exc}"
            ) from exc

        return self

    def transform_features(self, X: pd.DataFrame) -> Any:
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
        preds = np.asarray(self.estimator.predict(X_mat), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise TrainingExecutionError(
                f"Regressor '{self.model_spec.display_name}' produced non-finite predictions."
            )
        return preds
