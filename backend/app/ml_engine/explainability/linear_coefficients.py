"""Linear model coefficient analysis with explicit output-space and scaling context."""

from typing import Any

import numpy as np

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    NON_CAUSAL_DISCLAIMER,
    ExplanationMethodId,
    ExplanationOutputSpace,
    sanitize_float,
)
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityExecutionError,
)
from app.ml_engine.explainability.feature_mapping import build_feature_lineage
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY


def _resolve_linear_output_space(ctx: ExplainedArtifactContext) -> tuple[str, str | None]:
    if ctx.task_family == "classification":
        if ctx.model_id == "logistic_regression":
            return ExplanationOutputSpace.LOG_ODDS.value, None
        return ExplanationOutputSpace.DECISION_FUNCTION.value, None
    if ctx.is_target_transformed:
        return (
            ExplanationOutputSpace.TRANSFORMED_TARGET.value,
            f"Target transformation '{ctx.target_transform_method}' is active; coefficients "
            "describe linear effects in the transformed target space, not original target units.",
        )
    return ExplanationOutputSpace.RAW_PREDICTION.value, None


def _extract_coef_row(
    coef_arr: np.ndarray,
    intercept_arr: np.ndarray | None,
    ctx: ExplainedArtifactContext,
    target_class: str | None,
) -> tuple[np.ndarray, float | None, str | None]:
    if ctx.task_family == "regression":
        row = np.asarray(coef_arr, dtype=float).ravel()
        b = sanitize_float(intercept_arr.ravel()[0]) if intercept_arr is not None else None
        return row, b, None

    if coef_arr.ndim == 1 or (coef_arr.ndim == 2 and coef_arr.shape[0] == 1):
        row = coef_arr.ravel()
        pos_class = ctx.class_names[1] if len(ctx.class_names) >= 2 else "positive"
        if target_class is not None and ctx.class_names and target_class not in ctx.class_names:
            raise ExplainabilityCompatibilityError(
                f"Unknown target_class '{target_class}'. Available: {list(ctx.class_names)}."
            )
        if (
            target_class is not None
            and len(ctx.class_names) >= 2
            and target_class == ctx.class_names[0]
        ):
            row = -row
            b_val = (
                -float(intercept_arr.ravel()[0])
                if intercept_arr is not None and intercept_arr.size > 0
                else None
            )
            return row, sanitize_float(b_val), ctx.class_names[0]
        b_val = (
            float(intercept_arr.ravel()[0])
            if intercept_arr is not None and intercept_arr.size > 0
            else None
        )
        return row, sanitize_float(b_val), pos_class

    # Multiclass (n_classes, n_features)
    if not ctx.class_names or coef_arr.shape[0] != len(ctx.class_names):
        idx = 0
        cls_name = target_class or "class_0"
    else:
        if target_class is None:
            idx = 0
            cls_name = ctx.class_names[0]
        elif target_class in ctx.class_names:
            idx = ctx.class_names.index(target_class)
            cls_name = target_class
        else:
            raise ExplainabilityCompatibilityError(
                f"Unknown target_class '{target_class}'. Available: {list(ctx.class_names)}."
            )
    b_val = (
        float(intercept_arr.ravel()[idx])
        if intercept_arr is not None and intercept_arr.size > idx
        else None
    )
    return np.asarray(coef_arr[idx], dtype=float).ravel(), sanitize_float(b_val), cls_name


def compute_linear_coefficients(
    ctx: ExplainedArtifactContext,
    *,
    target_class: str | None = None,
) -> dict[str, Any]:
    """Extract linear model coefficients with lineage, scaling context, and output space."""
    spec = DEFAULT_EXPLANATION_REGISTRY.get(ExplanationMethodId.LINEAR_COEFFICIENTS.value)
    compatible, _, reasons = spec.check_compatibility(
        ctx.model_spec,
        problem_type=ctx.problem_type,
        estimator=ctx.fitted_estimator,
    )
    if not compatible:
        raise ExplainabilityCompatibilityError(
            " ".join(reasons)
            if reasons
            else f"Model '{ctx.model_id}' does not support linear coefficient analysis."
        )

    raw_coef = getattr(ctx.fitted_estimator, "coef_", None)
    if raw_coef is None:
        raise ExplainabilityCompatibilityError(
            f"Fitted estimator '{ctx.model_id}' does not expose `coef_`."
        )

    coef_arr = np.asarray(raw_coef, dtype=float)
    raw_intercept = getattr(ctx.fitted_estimator, "intercept_", None)
    intercept_arr = np.asarray(raw_intercept, dtype=float) if raw_intercept is not None else None

    row, intercept_val, resolved_class = _extract_coef_row(
        coef_arr, intercept_arr, ctx, target_class
    )
    if row.shape[0] != len(ctx.output_features):
        raise ExplainabilityExecutionError(
            f"Coefficient length ({row.shape[0]}) does not match output features "
            f"({len(ctx.output_features)})."
        )

    lineage = build_feature_lineage(ctx)
    by_out = lineage.by_output_feature()
    output_space, target_transform_note = _resolve_linear_output_space(ctx)

    items: list[dict[str, Any]] = []
    for idx, out_feat in enumerate(ctx.output_features):
        val = sanitize_float(row[idx])
        if val is None:
            val = 0.0
        direction = "positive" if val > 0 else ("negative" if val < 0 else "zero")
        entry = by_out[out_feat]
        items.append(
            {
                "feature": out_feat,
                "coefficient": val,
                "abs_coefficient": abs(val),
                "direction": direction,
                "source_columns": list(entry.source_columns),
                "transformation_chain": list(entry.transformation_chain),
                "is_engineered": entry.is_engineered,
                "is_multi_source": entry.is_multi_source,
            }
        )

    items.sort(key=lambda item: item["abs_coefficient"], reverse=True)
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank

    scaling_applied = (
        any(
            "scaling:" in step or "model_adapter_scale" in step
            for e in lineage.entries
            for step in e.transformation_chain
        )
        or ctx.model_spec.scaling_recommended
    )

    return {
        "method": ExplanationMethodId.LINEAR_COEFFICIENTS.value,
        "display_name": spec.display_name,
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "output_space": output_space,
        "target_class": resolved_class,
        "available_classes": list(ctx.class_names),
        "intercept": intercept_val,
        "coefficients": items,
        "preprocessing_context": {
            "scaling_applied_or_recommended": scaling_applied,
            "target_transform_method": ctx.target_transform_method,
            "target_transform_note": target_transform_note,
        },
        "limitations": list(spec.limitations),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
