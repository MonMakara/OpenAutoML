"""Model-native feature importance extraction for tree and ensemble estimators."""

from typing import Any

import numpy as np

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    NON_CAUSAL_DISCLAIMER,
    ExplanationMethodId,
    sanitize_float,
)
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityExecutionError,
)
from app.ml_engine.explainability.feature_mapping import (
    aggregate_additive_contributions,
    build_feature_lineage,
)
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY


def _resolve_importance_definition(ctx: ExplainedArtifactContext) -> str:
    if ctx.model_id in {
        "decision_tree_classifier",
        "random_forest_classifier",
        "extra_trees_classifier",
    }:
        return "mean_decrease_in_impurity"
    if ctx.model_id in {
        "decision_tree_regressor",
        "random_forest_regressor",
        "extra_trees_regressor",
    }:
        return "mean_decrease_in_variance_impurity"
    if ctx.model_id in {
        "gradient_boosting_classifier",
        "gradient_boosting_regressor",
        "adaboost_classifier",
        "adaboost_regressor",
    }:
        return "ensemble_weighted_impurity_decrease"
    return "model_native_split_importance"


def compute_native_importance(ctx: ExplainedArtifactContext) -> dict[str, Any]:
    """Extract ranked model-native feature importances with lineage and limitations."""
    spec = DEFAULT_EXPLANATION_REGISTRY.get(ExplanationMethodId.NATIVE_IMPORTANCE.value)
    compatible, _, reasons = spec.check_compatibility(
        ctx.model_spec,
        problem_type=ctx.problem_type,
        estimator=ctx.fitted_estimator,
    )
    if not compatible:
        raise ExplainabilityCompatibilityError(
            " ".join(reasons)
            if reasons
            else f"Model '{ctx.model_id}' does not support native importance."
        )

    raw_importances = getattr(ctx.fitted_estimator, "feature_importances_", None)
    if raw_importances is None:
        raise ExplainabilityCompatibilityError(
            f"Fitted estimator '{ctx.model_id}' does not expose `feature_importances_`."
        )

    arr = np.asarray(raw_importances, dtype=float).ravel()
    if arr.shape[0] != len(ctx.output_features):
        raise ExplainabilityExecutionError(
            f"Importance vector length ({arr.shape[0]}) does not match output features "
            f"({len(ctx.output_features)})."
        )

    total = float(np.sum(np.maximum(arr, 0.0)))
    lineage = build_feature_lineage(ctx)
    by_out = lineage.by_output_feature()

    transformed_items: list[dict[str, Any]] = []
    transformed_map: dict[str, float] = {}
    for idx, out_feat in enumerate(ctx.output_features):
        raw_val = sanitize_float(arr[idx])
        if raw_val is None:
            raw_val = 0.0
        norm_val = (raw_val / total) if total > 0 else 0.0
        entry = by_out[out_feat]
        transformed_map[out_feat] = raw_val
        transformed_items.append(
            {
                "feature": out_feat,
                "importance": raw_val,
                "normalized_importance": norm_val,
                "source_columns": list(entry.source_columns),
                "transformation_chain": list(entry.transformation_chain),
                "is_engineered": entry.is_engineered,
                "is_multi_source": entry.is_multi_source,
            }
        )

    transformed_items.sort(key=lambda item: item["importance"], reverse=True)
    for rank, item in enumerate(transformed_items, start=1):
        item["rank"] = rank

    orig_items, agg_method = aggregate_additive_contributions(
        lineage, transformed_map, absolute=True
    )
    for rank, item in enumerate(orig_items, start=1):
        item["rank"] = rank
        item["importance"] = item.pop("value")
        item["normalized_importance"] = (item["importance"] / total) if total > 0 else 0.0

    return {
        "method": ExplanationMethodId.NATIVE_IMPORTANCE.value,
        "display_name": spec.display_name,
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "importance_definition": _resolve_importance_definition(ctx),
        "transformed_features": transformed_items,
        "original_features": orig_items,
        "aggregation_method": agg_method,
        "limitations": list(spec.limitations),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
