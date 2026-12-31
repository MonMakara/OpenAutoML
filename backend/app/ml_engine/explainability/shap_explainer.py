"""Optional SHAP integration with strategy selection, output-space tracking, and additivity checks."""

import importlib
from typing import Any

import numpy as np
from scipy import sparse

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    NON_CAUSAL_DISCLAIMER,
    ExplanationMethodId,
    ExplanationOutputSpace,
    sanitize_float,
)
from app.ml_engine.explainability.data_selection import ExplanationDataSelection
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityDependencyError,
    ExplainabilityExecutionError,
)
from app.ml_engine.explainability.registry import (
    DEFAULT_EXPLANATION_REGISTRY,
    LINEAR_MODEL_IDS,
    TREE_ENSEMBLE_MODEL_IDS,
)

MAX_KERNEL_SHAP_BACKGROUND = 50
MAX_KERNEL_SHAP_EXPLAIN = 50


def is_shap_available() -> bool:
    return importlib.util.find_spec("shap") is not None


def select_shap_strategy(ctx: ExplainedArtifactContext) -> str:
    """Select the most appropriate SHAP explainer strategy for the fitted estimator."""
    if ctx.model_id in TREE_ENSEMBLE_MODEL_IDS:
        return "tree_explainer"
    if ctx.model_id in LINEAR_MODEL_IDS:
        if (
            ctx.model_id in {"svc", "svr"}
            and getattr(ctx.fitted_estimator, "kernel", None) != "linear"
        ):
            return "kernel_explainer"
        return "linear_explainer"
    return "kernel_explainer"


def _to_dense_array(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix, dtype=float)


def _resolve_shap_output_space(ctx: ExplainedArtifactContext, strategy: str) -> str:
    if ctx.task_family == "regression":
        if ctx.is_target_transformed:
            return ExplanationOutputSpace.TRANSFORMED_TARGET.value
        return ExplanationOutputSpace.RAW_PREDICTION.value
    if strategy == "kernel_explainer" and ctx.model_spec.supports_predict_proba:
        return ExplanationOutputSpace.PROBABILITY.value
    if ctx.model_id == "logistic_regression":
        return ExplanationOutputSpace.LOG_ODDS.value
    if ctx.model_id in {"svc"}:
        return ExplanationOutputSpace.DECISION_FUNCTION.value
    return ExplanationOutputSpace.RAW_PREDICTION.value


def compute_shap_values(
    ctx: ExplainedArtifactContext,
    data_selection: ExplanationDataSelection,
    *,
    target_class: str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute bounded SHAP values using optional `shap` library with strict output-space tracking."""
    spec = DEFAULT_EXPLANATION_REGISTRY.get(ExplanationMethodId.SHAP.value)
    compatible, _, reasons = spec.check_compatibility(
        ctx.model_spec, problem_type=ctx.problem_type, estimator=ctx.fitted_estimator
    )
    if not compatible:
        raise ExplainabilityCompatibilityError(
            " ".join(reasons) if reasons else f"Model '{ctx.model_id}' is incompatible with SHAP."
        )

    try:
        shap_mod = importlib.import_module("shap")
    except ImportError as exc:
        raise ExplainabilityDependencyError(
            "Optional dependency 'shap' is not installed in this environment. "
            "Core explanation methods (native importance, linear coefficients, permutation "
            "importance, partial dependence, and ICE) remain fully available."
        ) from exc

    strategy = select_shap_strategy(ctx)
    X_bg_raw, out_features = ctx.transform_to_model_input(data_selection.background_X)
    X_ex_raw, _ = ctx.transform_to_model_input(data_selection.explain_X)
    X_bg = _to_dense_array(X_bg_raw)
    X_ex = _to_dense_array(X_ex_raw)

    if strategy == "kernel_explainer":
        X_bg = X_bg[:MAX_KERNEL_SHAP_BACKGROUND]
        X_ex = X_ex[:MAX_KERNEL_SHAP_EXPLAIN]

    try:
        if strategy == "tree_explainer":
            explainer = shap_mod.TreeExplainer(ctx.fitted_estimator, data=X_bg)
            raw_sv = explainer.shap_values(X_ex)
            expected_val = explainer.expected_value
        elif strategy == "linear_explainer":
            explainer = shap_mod.LinearExplainer(ctx.fitted_estimator, X_bg)
            raw_sv = explainer.shap_values(X_ex)
            expected_val = explainer.expected_value
        else:
            if ctx.task_family == "classification" and ctx.model_spec.supports_predict_proba:
                pred_fn = ctx.fitted_estimator.predict_proba
            else:
                pred_fn = ctx.fitted_estimator.predict
            explainer = shap_mod.KernelExplainer(pred_fn, X_bg)
            raw_sv = explainer.shap_values(X_ex, nsamples=100)
            expected_val = explainer.expected_value
    except Exception as exc:
        raise ExplainabilityExecutionError(f"SHAP computation failed: {exc}") from exc

    # Normalize SHAP output across binary, multiclass, and regression shapes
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

    if isinstance(raw_sv, list):
        chosen_idx = min(class_idx, len(raw_sv) - 1)
        sv_2d = np.asarray(raw_sv[chosen_idx], dtype=float)
        base_arr = np.asarray(expected_val, dtype=float).ravel()
        base_value = float(base_arr[min(chosen_idx, len(base_arr) - 1)])
    else:
        sv_arr = np.asarray(raw_sv, dtype=float)
        if sv_arr.ndim == 3:
            chosen_idx = min(class_idx, sv_arr.shape[2] - 1)
            sv_2d = sv_arr[:, :, chosen_idx]
            base_arr = np.asarray(expected_val, dtype=float).ravel()
            base_value = float(base_arr[min(chosen_idx, len(base_arr) - 1)])
        else:
            sv_2d = sv_arr
            base_arr = np.asarray(expected_val, dtype=float).ravel()
            base_value = float(base_arr[0]) if base_arr.size > 0 else 0.0

    output_space = _resolve_shap_output_space(ctx, strategy)

    # Verify additivity in the explainer's own output space
    reconstructed = base_value + np.sum(sv_2d, axis=1)
    max_err: float | None = None
    additivity_verified = False
    try:
        if output_space == ExplanationOutputSpace.PROBABILITY.value:
            model_out = ctx.fitted_estimator.predict_proba(X_ex)[:, class_idx]
        elif (
            output_space == ExplanationOutputSpace.LOG_ODDS.value
            or output_space == ExplanationOutputSpace.DECISION_FUNCTION.value
        ):
            dec = ctx.fitted_estimator.decision_function(X_ex)
            if dec.ndim == 1:
                model_out = dec if class_idx == 1 else -dec
            else:
                model_out = dec[:, class_idx]
        else:
            model_out = ctx.fitted_estimator.predict(X_ex)
        max_err = sanitize_float(np.max(np.abs(reconstructed - np.asarray(model_out, dtype=float))))
        additivity_verified = max_err is not None and max_err < 1e-3
    except Exception:
        additivity_verified = False

    return {
        "method": ExplanationMethodId.SHAP.value,
        "display_name": spec.display_name,
        "explainer_type": strategy,
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "output_space": output_space,
        "target_class": resolved_class,
        "available_classes": list(ctx.class_names),
        "base_value": sanitize_float(base_value) or 0.0,
        "shap_values": sv_2d,
        "feature_matrix": X_ex,
        "output_features": list(out_features),
        "background_sample_size": int(X_bg.shape[0]),
        "background_partition": data_selection.background_partition,
        "explained_count": int(sv_2d.shape[0]),
        "explain_partition": data_selection.explain_partition,
        "random_state": random_state,
        "additivity_verified": additivity_verified,
        "max_additivity_error": max_err,
        "limitations": list(spec.limitations),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
