"""Partial Dependence Plot (PDP) analysis over original input features."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    DEFAULT_PDP_GRID_RESOLUTION,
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
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY

MAX_PDP_EVALUATIONS = 25_000
MAX_PDP_CATEGORIES = 20


def _evaluate_pipeline_scalar(
    ctx: ExplainedArtifactContext,
    X_df: pd.DataFrame,
    class_idx: int,
) -> tuple[np.ndarray, str]:
    if ctx.task_family == "classification":
        proba = ctx.predict_proba_original(X_df)
        if proba is not None:
            return proba[:, class_idx].astype(float), ExplanationOutputSpace.PROBABILITY.value
        dec = ctx.decision_function_original(X_df)
        if dec is not None:
            if dec.ndim == 1:
                arr = dec if class_idx == 1 else -dec
            else:
                arr = dec[:, class_idx]
            return arr.astype(float), ExplanationOutputSpace.DECISION_FUNCTION.value
        return ctx.predict_original(X_df).astype(float), ExplanationOutputSpace.RAW_PREDICTION.value
    return ctx.predict_original(X_df).astype(float), ExplanationOutputSpace.RAW_PREDICTION.value


def _build_numeric_grid(series: pd.Series, grid_resolution: int) -> list[float]:
    arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ExplainabilityDataError("Selected numerical feature contains no finite values.")
    lo = float(np.percentile(arr, 2))
    hi = float(np.percentile(arr, 98))
    if lo == hi:
        return [lo]
    grid = np.unique(np.linspace(lo, hi, grid_resolution))
    return [round(float(v), 6) for v in grid]


def compute_partial_dependence(
    ctx: ExplainedArtifactContext,
    data_selection: ExplanationDataSelection,
    *,
    features: list[str],
    grid_resolution: int = DEFAULT_PDP_GRID_RESOLUTION,
    target_class: str | None = None,
) -> dict[str, Any]:
    """Compute 1D or 2D partial dependence over original input features."""
    spec = DEFAULT_EXPLANATION_REGISTRY.get(ExplanationMethodId.PARTIAL_DEPENDENCE.value)
    compatible, _, reasons = spec.check_compatibility(
        ctx.model_spec, problem_type=ctx.problem_type, estimator=ctx.fitted_estimator
    )
    if not compatible:
        raise ExplainabilityCompatibilityError(
            " ".join(reasons) if reasons else f"Model '{ctx.model_id}' does not support PDP."
        )

    if not features or len(features) > 2:
        raise ExplainabilityConfigError("Partial dependence supports 1 or 2 features.")
    if len(set(features)) != len(features):
        raise ExplainabilityConfigError("Partial dependence features must be distinct.")
    for feat in features:
        if feat not in ctx.input_features:
            raise ExplainabilityCompatibilityError(
                f"Feature '{feat}' is not in the model's input features."
            )

    if grid_resolution < 2 or grid_resolution > MAX_PDP_GRID_RESOLUTION:
        raise ExplainabilityConfigError(
            f"grid_resolution must be between 2 and {MAX_PDP_GRID_RESOLUTION}."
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

    ref_df = data_selection.background_X.copy()
    n_ref = len(ref_df)
    if n_ref == 0:
        raise ExplainabilityDataError("Reference dataset for partial dependence is empty.")

    output_space = ExplanationOutputSpace.RAW_PREDICTION.value

    if len(features) == 1:
        feat = features[0]
        is_num = pd.api.types.is_numeric_dtype(ref_df[feat]) and not pd.api.types.is_bool_dtype(
            ref_df[feat]
        )
        if is_num:
            grid_vals: list[Any] = _build_numeric_grid(ref_df[feat], grid_resolution)
            kind = "1d_numeric"
        else:
            cats = list(dict.fromkeys(ref_df[feat].dropna().astype(str).tolist()))[
                :MAX_PDP_CATEGORIES
            ]
            if not cats:
                raise ExplainabilityDataError(f"Categorical feature '{feat}' has no valid values.")
            grid_vals = cats
            kind = "1d_categorical"

        if len(grid_vals) * n_ref > MAX_PDP_EVALUATIONS:
            raise ExplainabilityConfigError(
                "Requested PDP evaluation exceeds maximum computational budget."
            )

        avg_preds: list[float] = []
        for val in grid_vals:
            X_mod = ref_df.copy()
            X_mod[feat] = val
            scores, output_space = _evaluate_pipeline_scalar(ctx, X_mod, class_idx)
            avg_preds.append(round(sanitize_float(np.mean(scores)) or 0.0, 6))

        return {
            "method": ExplanationMethodId.PARTIAL_DEPENDENCE.value,
            "display_name": spec.display_name,
            "kind": kind,
            "features": [feat],
            "model_id": ctx.model_id,
            "model_display_name": ctx.display_name,
            "problem_type": ctx.problem_type,
            "output_space": output_space,
            "target_class": resolved_class,
            "available_classes": list(ctx.class_names),
            "grid_values": grid_vals,
            "average_predictions": avg_preds,
            "reference_sample_size": n_ref,
            "reference_partition": data_selection.background_partition,
            "limitations": list(spec.limitations),
            "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
        }

    # 2D numeric interaction PDP
    f1, f2 = features
    for feat in (f1, f2):
        if not pd.api.types.is_numeric_dtype(ref_df[feat]) or pd.api.types.is_bool_dtype(
            ref_df[feat]
        ):
            raise ExplainabilityCompatibilityError(
                f"2D partial dependence requires numerical features; '{feat}' is non-numerical."
            )
    eff_res = min(grid_resolution, 15)
    g1 = _build_numeric_grid(ref_df[f1], eff_res)
    g2 = _build_numeric_grid(ref_df[f2], eff_res)
    if len(g1) * len(g2) * n_ref > MAX_PDP_EVALUATIONS:
        raise ExplainabilityConfigError(
            "Requested 2D PDP evaluation exceeds maximum computational budget."
        )

    matrix: list[list[float]] = []
    for v1 in g1:
        row_vals: list[float] = []
        for v2 in g2:
            X_mod = ref_df.copy()
            X_mod[f1] = v1
            X_mod[f2] = v2
            scores, output_space = _evaluate_pipeline_scalar(ctx, X_mod, class_idx)
            row_vals.append(round(sanitize_float(np.mean(scores)) or 0.0, 6))
        matrix.append(row_vals)

    return {
        "method": ExplanationMethodId.PARTIAL_DEPENDENCE.value,
        "display_name": spec.display_name,
        "kind": "2d_numeric",
        "features": [f1, f2],
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "output_space": output_space,
        "target_class": resolved_class,
        "available_classes": list(ctx.class_names),
        "grid_values_x": g1,
        "grid_values_y": g2,
        "average_prediction_matrix": matrix,
        "reference_sample_size": n_ref,
        "reference_partition": data_selection.background_partition,
        "limitations": list(spec.limitations),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
