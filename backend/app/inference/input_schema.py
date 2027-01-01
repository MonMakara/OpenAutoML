"""Prediction input schema derivation from verified fitted pipelines (Step 3 / AML-130)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from app.inference.exceptions import InferenceArtifactError
from app.inference.model_resolver import ResolvedModelContext

MAX_EXPOSED_CATEGORIES = 100
SUPPORTED_DATETIME_FORMATS: tuple[str, ...] = (
    "YYYY-MM-DD",
    "YYYY-MM-DD HH:MM:SS",
    "YYYY-MM-DDTHH:MM:SS",
    "ISO-8601",
)
RANGE_POLICY_NOTE = (
    "Observed training minimum and maximum values are informational only and are NOT enforced as "
    "hard prediction boundaries; values outside observed ranges trigger advisory warnings instead "
    "of automatic rejection unless the fitted pipeline cannot process them safely."
)


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class FeatureFieldSpec:
    """Schema specification for one original user-supplied input feature."""

    name: str
    position: int
    data_type: str  # numerical | categorical | boolean | datetime | text | unknown
    required: bool = True
    nullable: bool = True
    allowed_categories: list[str] | None = None
    unknown_category_behavior: str = "not_applicable"
    observed_min: float | None = None
    observed_max: float | None = None
    observed_mean: float | None = None
    observed_std: float | None = None
    supported_datetime_formats: list[str] | None = None
    missing_value_handling: str = "pipeline_imputation"
    generated_feature_dependencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PredictionInputSchema:
    """Complete prediction input schema separating original, generated & estimator features."""

    model_version_id: str | None
    artifact_id: str
    problem_type: str
    target_column: str
    original_input_features: list[FeatureFieldSpec]
    generated_preprocessing_features: list[str]
    transformed_estimator_features: list[str]
    extra_columns_policy: str = "reject_unknown"
    range_policy_note: str = RANGE_POLICY_NOTE

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.original_input_features]

    def by_name(self) -> dict[str, FeatureFieldSpec]:
        return {f.name: f for f in self.original_input_features}

    def build_synthetic_example(self) -> dict[str, Any]:
        """Generate a clearly synthetic, schema-valid example (never private training rows)."""
        example: dict[str, Any] = {}
        for spec in self.original_input_features:
            if spec.data_type == "numerical":
                if spec.observed_mean is not None:
                    example[spec.name] = round(spec.observed_mean, 4)
                elif spec.observed_min is not None and spec.observed_max is not None:
                    example[spec.name] = round((spec.observed_min + spec.observed_max) / 2.0, 4)
                else:
                    example[spec.name] = 0.0
            elif spec.data_type == "boolean":
                example[spec.name] = False
            elif spec.data_type == "datetime":
                example[spec.name] = "2026-01-15"
            elif spec.allowed_categories:
                example[spec.name] = spec.allowed_categories[0]
            else:
                example[spec.name] = f"sample_{spec.name}"
        return example

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version_id": self.model_version_id,
            "artifact_id": self.artifact_id,
            "problem_type": self.problem_type,
            "target_column": self.target_column,
            "required_feature_count": len(self.original_input_features),
            "original_input_features": [f.to_dict() for f in self.original_input_features],
            "generated_preprocessing_features": list(self.generated_preprocessing_features),
            "transformed_estimator_features": list(self.transformed_estimator_features),
            "extra_columns_policy": self.extra_columns_policy,
            "range_policy_note": self.range_policy_note,
            "synthetic_example": self.build_synthetic_example(),
            "synthetic_example_notice": (
                "Synthetic example values are derived strictly from aggregate schema metadata "
                "and never expose raw training records."
            ),
        }


def _inspect_fitted_pipeline_metadata(pipeline: Any) -> dict[str, Any]:
    """Introspect a fitted OpenAutoML pipeline for column types, categories, and imputers."""
    numeric_cols: set[str] = set()
    categorical_cols: set[str] = set()
    categories_by_col: dict[str, list[str]] = {}
    unknown_behavior_by_col: dict[str, str] = {}
    imputer_by_col: dict[str, str] = {}
    post_user_features: list[str] = []

    model_spec = getattr(pipeline, "model_spec", None)
    supports_native_missing = bool(getattr(model_spec, "supports_missing_values", False))
    user_prep = getattr(pipeline, "user_preprocessor_", None)
    has_user_missing_handler = bool(
        user_prep is not None
        and getattr(user_prep, "config", None) is not None
        and getattr(getattr(user_prep, "config", None), "missing_values", None) is not None
    )

    def _transformer_has_imputer(transformer: Any) -> bool:
        if transformer is None or transformer == "passthrough":
            return False
        if hasattr(transformer, "named_steps"):
            for step_name, step_obj in transformer.named_steps.items():
                if "imput" in str(step_name).lower() or "imput" in type(step_obj).__name__.lower():
                    return True
            return False
        return "imput" in type(transformer).__name__.lower()

    adapter = getattr(pipeline, "model_adapter_", None)
    if adapter is not None and hasattr(adapter, "transformers_"):
        for name, transformer, cols in adapter.transformers_:
            col_list = [str(c) for c in cols] if isinstance(cols, (list, tuple, np.ndarray)) else []
            has_imp = _transformer_has_imputer(transformer)
            if name == "num":
                numeric_cols.update(col_list)
                for col in col_list:
                    if has_imp:
                        imputer_by_col[col] = "median_imputation"
                    elif has_user_missing_handler:
                        imputer_by_col[col] = "user_pipeline_imputation"
                    elif supports_native_missing:
                        imputer_by_col[col] = "estimator_native_missing"
                    else:
                        imputer_by_col[col] = "not_imputed"
            elif name == "cat":
                categorical_cols.update(col_list)
                for col in col_list:
                    if has_imp:
                        imputer_by_col[col] = "most_frequent_imputation"
                    elif has_user_missing_handler:
                        imputer_by_col[col] = "user_pipeline_imputation"
                    elif supports_native_missing:
                        imputer_by_col[col] = "estimator_native_missing"
                    else:
                        imputer_by_col[col] = "not_imputed"
                # Extract OneHotEncoder categories if fitted
                ohe = None
                if hasattr(transformer, "named_steps"):
                    ohe = transformer.named_steps.get("onehot") or transformer.named_steps.get(
                        "encoder"
                    )
                if ohe is not None and hasattr(ohe, "categories_"):
                    handle_unk = str(getattr(ohe, "handle_unknown", "ignore"))
                    for col, cats in zip(col_list, ohe.categories_, strict=False):
                        cat_vals = [str(v) for v in list(cats)[:MAX_EXPOSED_CATEGORIES]]
                        categories_by_col[col] = cat_vals
                        unknown_behavior_by_col[col] = handle_unk

    post_user = getattr(pipeline, "post_user_features_", None)
    if post_user:
        post_user_features = [str(c) for c in post_user]
    else:
        user_prep = getattr(pipeline, "user_preprocessor_", None)
        if user_prep is not None:
            raw_out = getattr(user_prep, "output_feature_names_", None)
            if raw_out:
                post_user_features = [str(c) for c in raw_out]

    return {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "categories_by_col": categories_by_col,
        "unknown_behavior_by_col": unknown_behavior_by_col,
        "imputer_by_col": imputer_by_col,
        "post_user_features": post_user_features,
    }


def derive_prediction_input_schema(
    ctx: ResolvedModelContext,
    bundle: dict[str, Any],
    *,
    dataset_schema: dict[str, Any] | None = None,
) -> PredictionInputSchema:
    """Derive a complete PredictionInputSchema from resolved context, fitted pipeline & metadata."""
    metadata = bundle.get("metadata") or {}
    pipeline = bundle.get("pipeline")
    if pipeline is None:
        raise InferenceArtifactError("Loaded model bundle is missing its fitted pipeline.")

    input_features = [str(c) for c in (ctx.input_features or metadata.get("input_features") or [])]
    if not input_features:
        raise InferenceArtifactError("Model artifact does not declare original input_features.")
    if ctx.target_column and ctx.target_column in input_features:
        raise InferenceArtifactError(
            f"Target column '{ctx.target_column}' must never be required as a prediction input."
        )

    output_features = [str(c) for c in (metadata.get("output_features") or [])]
    pipe_info = _inspect_fitted_pipeline_metadata(pipeline)

    # Index dataset_schema metadata if provided
    ds_cols: dict[str, dict[str, Any]] = {}
    num_stats: dict[str, dict[str, Any]] = {}
    if isinstance(dataset_schema, dict):
        for col_entry in dataset_schema.get("columns") or []:
            if isinstance(col_entry, dict) and col_entry.get("name"):
                ds_cols[str(col_entry["name"])] = col_entry
        if isinstance(dataset_schema.get("numerical_summary"), dict):
            num_stats = dataset_schema["numerical_summary"]

    input_set = set(input_features)
    generated_features = [f for f in pipe_info["post_user_features"] if f not in input_set]

    specs: list[FeatureFieldSpec] = []
    for pos, col in enumerate(input_features):
        ds_col = ds_cols.get(col, {})
        inferred = str(ds_col.get("inferred_type") or ds_col.get("detected_type") or "").lower()
        if col in pipe_info["numeric_cols"] or inferred in {
            "numerical",
            "numeric",
            "integer",
            "float",
        }:
            dtype = "numerical"
        elif inferred == "boolean":
            dtype = "boolean"
        elif inferred == "datetime":
            dtype = "datetime"
        elif inferred == "text":
            dtype = "text"
        elif col in pipe_info["categorical_cols"] or inferred == "categorical":
            dtype = "categorical"
        else:
            dtype = "categorical" if col in pipe_info["categories_by_col"] else "unknown"

        stats = num_stats.get(col) if isinstance(num_stats.get(col), dict) else ds_col
        obs_min = _clean_float(stats.get("min")) if dtype == "numerical" else None
        obs_max = _clean_float(stats.get("max")) if dtype == "numerical" else None
        obs_mean = _clean_float(stats.get("mean")) if dtype == "numerical" else None
        obs_std = _clean_float(stats.get("std")) if dtype == "numerical" else None

        cats = pipe_info["categories_by_col"].get(col)
        unk_behavior = pipe_info["unknown_behavior_by_col"].get(
            col, "ignore" if dtype in {"categorical", "text"} else "not_applicable"
        )
        missing_handling = pipe_info["imputer_by_col"].get(col, "pipeline_imputation")
        nullable = missing_handling != "not_imputed"

        deps = [
            out_f
            for out_f in output_features
            if out_f == col
            or out_f == f"num__{col}"
            or out_f.startswith(f"cat__{col}_")
            or out_f.startswith(f"{col}_")
        ]

        specs.append(
            FeatureFieldSpec(
                name=col,
                position=pos,
                data_type=dtype,
                required=True,
                nullable=nullable,
                allowed_categories=cats,
                unknown_category_behavior=unk_behavior,
                observed_min=obs_min,
                observed_max=obs_max,
                observed_mean=obs_mean,
                observed_std=obs_std,
                supported_datetime_formats=list(SUPPORTED_DATETIME_FORMATS)
                if dtype == "datetime"
                else None,
                missing_value_handling=missing_handling,
                generated_feature_dependencies=deps[:50],
            )
        )

    return PredictionInputSchema(
        model_version_id=ctx.model_version_id,
        artifact_id=ctx.artifact_id,
        problem_type=ctx.problem_type,
        target_column=ctx.target_column,
        original_input_features=specs,
        generated_preprocessing_features=generated_features,
        transformed_estimator_features=output_features,
    )
