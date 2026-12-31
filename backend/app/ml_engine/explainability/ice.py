"""Individual Conditional Expectation (ICE) analysis with optional centering."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    DEFAULT_ICE_CURVES,
    DEFAULT_PDP_GRID_RESOLUTION,
    MAX_ICE_CURVES,
    MAX_PDP_GRID_RESOLUTION,
    NON_CAUSAL_DISCLAIMER,
    ExplanationMethodId,
    ExplanationOutputSpace,
    sanitize_float,
)
from app.ml_engine.explainability.data_selection import ExplanationDataSelection
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityConfigError,
    ExplainabilityDataError,
)
from app.ml_engine.explainability.partial_dependence import (
    _build_numeric_grid,
    _evaluate_pipeline_scalar,
)
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY


def compute_ice(
    ctx: ExplainedArtifactContext,
    data_selection: ExplanationDataSelection,
    *,
    feature: str,
    grid_resolution: int = DEFAULT_PDP_GRID_RESOLUTION,
    max_curves: int = DEFAULT_ICE_CURVES,
    centered: bool = False,
    target_class: str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute ICE curves and average PDP overlay for one numerical input feature."""
    spec = DEFAULT_EXPLANATION_REGISTRY.get(ExplanationMethodId.ICE.value)
    compatible, _, reasons = spec.check_compatibility(
        ctx.model_spec, problem_type=ctx.problem_type, estimator=ctx.fitted_estimator
    )
    if not compatible:
        raise ExplainabilityCompatibilityError(
            " ".join(reasons) if reasons else f"Model '{ctx.model_id}' does not support ICE."
        )

    if feature not in ctx.input_features:
        raise ExplainabilityCompatibilityError(
            f"Feature '{feature}' is not in the model's input features."
        )
    if grid_resolution < 2 or grid_resolution > MAX_PDP_GRID_RESOLUTION:
        raise ExplainabilityConfigError(
            f"grid_resolution must be between 2 and {MAX_PDP_GRID_RESOLUTION}."
        )
    if max_curves < 1 or max_curves > MAX_ICE_CURVES:
        raise ExplainabilityConfigError(f"max_curves must be between 1 and {MAX_ICE_CURVES}.")

    ex_df = data_selection.explain_X.copy()
    if len(ex_df) == 0:
        raise ExplainabilityDataError("Explanation dataset for ICE is empty.")
    if not pd.api.types.is_numeric_dtype(ex_df[feature]) or pd.api.types.is_bool_dtype(
        ex_df[feature]
    ):
        raise ExplainabilityCompatibilityError(
            f"ICE requires a numerical feature; '{feature}' is non-numerical."
        )

    class_idx = 0
    resolved_class: str | None = None
    if ctx.task_family == "classification" and ctx.class_names:
        if target_class is not None:
            if target_class not in ctx.class_names:
                raise ExplainabilityCompatibilityError(
                    f"Unknown target_class '{target_class}'. Available: {list(ctx.class_names)}."
                )
            class_idx = ctx.class_names.index(target_class)
        else:
            class_idx = 1 if len(ctx.class_names) == 2 else 0
        resolved_class = ctx.class_names[class_idx]

    grid_vals = _build_numeric_grid(ex_df[feature], grid_resolution)
    if len(ex_df) > max_curves:
        rng = np.random.default_rng(random_state)
        picked = sorted(rng.choice(len(ex_df), size=max_curves, replace=False).tolist())
        sampled_df = ex_df.iloc[picked].copy()
    else:
        sampled_df = ex_df.copy()

    n_curves = len(sampled_df)
    n_grid = len(grid_vals)
    curves_mat = np.zeros((n_curves, n_grid), dtype=float)
    output_space = ExplanationOutputSpace.RAW_PREDICTION.value

    for g_idx, g_val in enumerate(grid_vals):
        X_mod = sampled_df.copy()
        X_mod[feature] = g_val
        scores, output_space = _evaluate_pipeline_scalar(ctx, X_mod, class_idx)
        curves_mat[:, g_idx] = scores

    if centered and n_grid > 0:
        curves_mat = curves_mat - curves_mat[:, [0]]

    pdp_curve = np.mean(curves_mat, axis=0)
    curves_payload = [
        {
            "observation_index": int(sampled_df.index[i]),
            "values": [round(sanitize_float(v) or 0.0, 6) for v in curves_mat[i]],
        }
        for i in range(n_curves)
    ]

    return {
        "method": ExplanationMethodId.ICE.value,
        "display_name": spec.display_name,
        "feature": feature,
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "output_space": output_space,
        "target_class": resolved_class,
        "available_classes": list(ctx.class_names),
        "centered": centered,
        "grid_values": grid_vals,
        "pdp_curve": [round(sanitize_float(v) or 0.0, 6) for v in pdp_curve],
        "curves": curves_payload,
        "sample_size": n_curves,
        "original_count": len(ex_df),
        "partition": data_selection.explain_partition,
        "random_state": random_state,
        "limitations": list(spec.limitations),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
