"""Global SHAP summary, beeswarm distribution, and feature dependence payloads."""

from typing import Any

import numpy as np

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import sanitize_float
from app.ml_engine.explainability.data_selection import ExplanationDataSelection
from app.ml_engine.explainability.feature_mapping import (
    aggregate_additive_contributions,
    build_feature_lineage,
)
from app.ml_engine.explainability.shap_explainer import compute_shap_values

MAX_BEESWARM_POINTS_PER_FEATURE = 150
MAX_SUMMARY_FEATURES = 20


def compute_global_shap_summary(
    ctx: ExplainedArtifactContext,
    data_selection: ExplanationDataSelection,
    *,
    target_class: str | None = None,
    dependence_feature: str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute global SHAP importance, beeswarm distributions, and optional dependence data."""
    raw = compute_shap_values(
        ctx, data_selection, target_class=target_class, random_state=random_state
    )
    sv = np.asarray(raw["shap_values"], dtype=float)
    X_ex = np.asarray(raw["feature_matrix"], dtype=float)
    out_features: list[str] = raw["output_features"]
    lineage = build_feature_lineage(ctx)
    by_out = lineage.by_output_feature()

    mean_abs = np.mean(np.abs(sv), axis=0)
    mean_signed = np.mean(sv, axis=0)

    transformed_items: list[dict[str, Any]] = []
    mean_abs_map: dict[str, float] = {}
    for idx, feat in enumerate(out_features):
        m_abs = sanitize_float(mean_abs[idx]) or 0.0
        m_sig = sanitize_float(mean_signed[idx]) or 0.0
        mean_abs_map[feat] = m_abs
        entry = by_out[feat]
        transformed_items.append(
            {
                "feature": feat,
                "mean_abs_shap": round(m_abs, 6),
                "mean_shap": round(m_sig, 6),
                "source_columns": list(entry.source_columns),
                "is_multi_source": entry.is_multi_source,
            }
        )

    transformed_items.sort(key=lambda item: item["mean_abs_shap"], reverse=True)
    for rank, item in enumerate(transformed_items, start=1):
        item["rank"] = rank

    orig_items, agg_method = aggregate_additive_contributions(lineage, mean_abs_map, absolute=True)
    for rank, item in enumerate(orig_items, start=1):
        item["rank"] = rank
        item["mean_abs_shap"] = round(float(item.pop("value")), 6)

    # Bounded beeswarm points for top features
    beeswarm: list[dict[str, Any]] = []
    n_obs = sv.shape[0]
    sample_step = max(1, n_obs // MAX_BEESWARM_POINTS_PER_FEATURE)
    obs_indices = list(range(0, n_obs, sample_step))[:MAX_BEESWARM_POINTS_PER_FEATURE]

    for item in transformed_items[:MAX_SUMMARY_FEATURES]:
        feat = item["feature"]
        f_idx = out_features.index(feat)
        col_vals = X_ex[obs_indices, f_idx]
        c_min = float(np.nanmin(col_vals)) if col_vals.size > 0 else 0.0
        c_max = float(np.nanmax(col_vals)) if col_vals.size > 0 else 0.0
        span = c_max - c_min
        points = []
        for pos, row_i in enumerate(obs_indices):
            fval = sanitize_float(col_vals[pos])
            norm = ((fval - c_min) / span) if (fval is not None and span > 0) else 0.5
            points.append(
                {
                    "shap_value": round(sanitize_float(sv[row_i, f_idx]) or 0.0, 6),
                    "feature_value": fval,
                    "normalized_feature_value": round(float(norm), 4),
                }
            )
        beeswarm.append({"feature": feat, "points": points})

    # Optional dependence plot payload
    dependence: dict[str, Any] | None = None
    if dependence_feature:
        dep_idx: int | None = None
        if dependence_feature in out_features:
            dep_idx = out_features.index(dependence_feature)
        else:
            for idx, feat in enumerate(out_features):
                if by_out[feat].post_user_feature == dependence_feature or (
                    by_out[feat].source_columns == (dependence_feature,)
                ):
                    dep_idx = idx
                    break
        if dep_idx is not None:
            dep_points = [
                {
                    "feature_value": sanitize_float(X_ex[row_i, dep_idx]),
                    "shap_value": round(sanitize_float(sv[row_i, dep_idx]) or 0.0, 6),
                }
                for row_i in obs_indices
            ]
            dependence = {
                "feature": out_features[dep_idx],
                "requested_feature": dependence_feature,
                "points": dep_points,
            }

    return {
        "method": raw["method"],
        "display_name": raw["display_name"],
        "explainer_type": raw["explainer_type"],
        "model_id": raw["model_id"],
        "model_display_name": raw["model_display_name"],
        "problem_type": raw["problem_type"],
        "output_space": raw["output_space"],
        "target_class": raw["target_class"],
        "available_classes": raw["available_classes"],
        "base_value": raw["base_value"],
        "background_sample_size": raw["background_sample_size"],
        "background_partition": raw["background_partition"],
        "explained_count": raw["explained_count"],
        "explain_partition": raw["explain_partition"],
        "additivity_verified": raw["additivity_verified"],
        "max_additivity_error": raw["max_additivity_error"],
        "transformed_importance": transformed_items,
        "original_importance": orig_items,
        "aggregation_method": agg_method,
        "beeswarm": beeswarm,
        "dependence": dependence,
        "limitations": raw["limitations"],
        "non_causal_disclaimer": raw["non_causal_disclaimer"],
    }
