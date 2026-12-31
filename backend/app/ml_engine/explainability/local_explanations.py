"""Local single-prediction explanations with waterfall data and honest output spaces."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    NON_CAUSAL_DISCLAIMER,
    ExplanationOutputSpace,
    sanitize_float,
)
from app.ml_engine.explainability.data_selection import ExplanationDataSelection
from app.ml_engine.explainability.exceptions import ExplainabilityCompatibilityError
from app.ml_engine.explainability.linear_coefficients import (
    _extract_coef_row,
    _resolve_linear_output_space,
)
from app.ml_engine.explainability.registry import LINEAR_MODEL_IDS
from app.ml_engine.explainability.shap_explainer import compute_shap_values, is_shap_available


def _to_dense_row(mat: Any) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().ravel().astype(float)
    return np.asarray(mat, dtype=float).ravel()


def _to_dense_2d(mat: Any) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(float)
    return np.asarray(mat, dtype=float)


def explain_local_prediction(
    ctx: ExplainedArtifactContext,
    observation_X: pd.DataFrame,
    background_X: pd.DataFrame,
    *,
    method: str = "auto",
    target_class: str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Generate a local explanation (waterfall + contribution bar data) for one observation."""
    if len(observation_X) != 1:
        raise ExplainabilityCompatibilityError("Local explanation requires exactly 1 observation.")

    # 1. Genuine pipeline prediction
    raw_pred = ctx.predict_original(observation_X)[0]
    predicted_class: str | None = None
    predicted_value: Any = sanitize_float(raw_pred)
    probabilities: dict[str, float] | None = None

    if ctx.task_family == "classification":
        if ctx.label_manager is not None:
            predicted_class = str(ctx.label_manager.inverse_transform(np.array([raw_pred]))[0])
        else:
            predicted_class = str(raw_pred)
        predicted_value = predicted_class
        proba = ctx.predict_proba_original(observation_X)
        if proba is not None and ctx.class_names and proba.shape[1] == len(ctx.class_names):
            probabilities = {
                cls_name: round(sanitize_float(proba[0, i]) or 0.0, 6)
                for i, cls_name in enumerate(ctx.class_names)
            }

    # Resolve target class index for classification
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

    chosen_method = method
    if chosen_method == "auto":
        if is_shap_available():
            chosen_method = "shap"
        elif ctx.model_id in LINEAR_MODEL_IDS and (
            ctx.model_id not in {"svc", "svr"}
            or getattr(ctx.fitted_estimator, "kernel", None) == "linear"
        ):
            chosen_method = "linear_contribution"
        else:
            chosen_method = "local_marginal_sensitivity"

    limitations: list[str] = []
    contributions_list: list[dict[str, Any]] = []
    base_value = 0.0
    explained_output = 0.0
    output_space = ExplanationOutputSpace.RAW_PREDICTION.value

    if chosen_method == "shap":
        sel = ExplanationDataSelection(
            dataset_id=ctx.dataset_id,
            background_X=background_X,
            background_y=None,
            background_partition="train",
            background_original_count=len(background_X),
            background_sample_size=len(background_X),
            background_sampling_method="provided",
            explain_X=observation_X,
            explain_y=None,
            explain_partition="observation",
            explain_original_count=1,
            explain_sample_size=1,
            explain_sampling_method="single_observation",
            random_state=random_state,
        )
        shap_res = compute_shap_values(
            ctx, sel, target_class=resolved_class, random_state=random_state
        )
        sv_row = np.asarray(shap_res["shap_values"][0], dtype=float)
        x_row = _to_dense_row(shap_res["feature_matrix"][0])
        base_value = float(shap_res["base_value"])
        explained_output = float(base_value + np.sum(sv_row))
        output_space = str(shap_res["output_space"])
        limitations = list(shap_res["limitations"])
        for idx, feat in enumerate(shap_res["output_features"]):
            val = sanitize_float(sv_row[idx]) or 0.0
            contributions_list.append(
                {
                    "feature": feat,
                    "feature_value": sanitize_float(x_row[idx]),
                    "contribution": round(val, 6),
                    "abs_contribution": round(abs(val), 6),
                    "direction": "positive" if val > 0 else ("negative" if val < 0 else "neutral"),
                }
            )
    elif chosen_method == "linear_contribution":
        X_bg_t, out_feats = ctx.transform_to_model_input(background_X)
        X_obs_t, _ = ctx.transform_to_model_input(observation_X)
        X_bg_arr = _to_dense_2d(X_bg_t)
        x_obs = _to_dense_row(X_obs_t)
        bg_mean = np.mean(X_bg_arr, axis=0)

        coef_arr = np.asarray(ctx.fitted_estimator.coef_, dtype=float)
        raw_int = getattr(ctx.fitted_estimator, "intercept_", None)
        int_arr = np.asarray(raw_int, dtype=float) if raw_int is not None else None
        coef_row, intercept_val, resolved_class = _extract_coef_row(
            coef_arr, int_arr, ctx, resolved_class
        )
        output_space, note = _resolve_linear_output_space(ctx)
        if note:
            limitations.append(note)
        limitations.append(
            "Linear contributions are computed relative to the background feature mean in "
            "transformed model space."
        )
        b = intercept_val or 0.0
        base_value = float(b + np.dot(coef_row, bg_mean))
        contribs = coef_row * (x_obs - bg_mean)
        explained_output = float(base_value + np.sum(contribs))
        for idx, feat in enumerate(out_feats):
            val = sanitize_float(contribs[idx]) or 0.0
            contributions_list.append(
                {
                    "feature": feat,
                    "feature_value": sanitize_float(x_obs[idx]),
                    "contribution": round(val, 6),
                    "abs_contribution": round(abs(val), 6),
                    "direction": "positive" if val > 0 else ("negative" if val < 0 else "neutral"),
                }
            )
    else:
        # Model-agnostic local marginal sensitivity over original features
        chosen_method = "local_marginal_sensitivity"

        def _eval_scalar(df_in: pd.DataFrame) -> np.ndarray:
            if ctx.task_family == "classification":
                proba = ctx.predict_proba_original(df_in)
                if proba is not None:
                    return proba[:, class_idx]
                dec = ctx.decision_function_original(df_in)
                if dec is not None:
                    return dec if dec.ndim == 1 else dec[:, class_idx]
            return ctx.predict_original(df_in).astype(float)

        if ctx.task_family == "classification" and probabilities is not None:
            output_space = ExplanationOutputSpace.PROBABILITY.value
        elif (
            ctx.task_family == "classification"
            and ctx.decision_function_original(observation_X) is not None
        ):
            output_space = ExplanationOutputSpace.DECISION_FUNCTION.value
        else:
            output_space = ExplanationOutputSpace.RAW_PREDICTION.value

        bg_scores = _eval_scalar(background_X)
        obs_score = float(_eval_scalar(observation_X)[0])
        base_value = float(np.mean(bg_scores))
        explained_output = obs_score

        # Replace one original feature at a time with background values to estimate marginal shift
        for col in ctx.input_features:
            X_replaced = background_X.copy()
            X_replaced[col] = observation_X[col].iloc[0]
            with_feat = float(np.mean(_eval_scalar(X_replaced)))
            val = with_feat - base_value
            raw_fval = observation_X[col].iloc[0]
            fval_clean = sanitize_float(raw_fval)
            contributions_list.append(
                {
                    "feature": col,
                    "feature_value": fval_clean if fval_clean is not None else str(raw_fval),
                    "contribution": round(val, 6),
                    "abs_contribution": round(abs(val), 6),
                    "direction": "positive" if val > 0 else ("negative" if val < 0 else "neutral"),
                }
            )
        limitations.append(
            "Local marginal sensitivity measures single-feature replacement shifts from the "
            "background distribution; individual contributions are non-additive when features interact."
        )

    contributions_list.sort(key=lambda item: item["abs_contribution"], reverse=True)
    running = base_value
    waterfall_steps: list[dict[str, Any]] = []
    for item in contributions_list:
        start = running
        running = running + float(item["contribution"])
        waterfall_steps.append(
            {
                "feature": item["feature"],
                "feature_value": item["feature_value"],
                "contribution": item["contribution"],
                "start": round(start, 6),
                "end": round(running, 6),
                "direction": item["direction"],
            }
        )

    return {
        "method": chosen_method,
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "output_space": output_space,
        "target_class": resolved_class,
        "available_classes": list(ctx.class_names),
        "predicted_value": predicted_value,
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "base_value": round(base_value, 6),
        "explained_output_value": round(explained_output, 6),
        "contributions": contributions_list,
        "positive_contributions": [c for c in contributions_list if c["contribution"] > 0],
        "negative_contributions": [c for c in contributions_list if c["contribution"] < 0],
        "waterfall": {
            "base_value": round(base_value, 6),
            "steps": waterfall_steps,
            "final_value": round(explained_output, 6),
        },
        "background_sample_size": len(background_X),
        "limitations": limitations,
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
