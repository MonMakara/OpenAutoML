"""Optional LIME integration for bounded local surrogate explanations."""

import importlib
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    DEFAULT_LIME_NUM_SAMPLES,
    MAX_LIME_NUM_SAMPLES,
    NON_CAUSAL_DISCLAIMER,
    ExplanationMethodId,
    ExplanationOutputSpace,
    sanitize_float,
)
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityConfigError,
    ExplainabilityDependencyError,
    ExplainabilityExecutionError,
)
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY


def is_lime_available() -> bool:
    return importlib.util.find_spec("lime") is not None


def compute_lime_explanation(
    ctx: ExplainedArtifactContext,
    observation_X: pd.DataFrame,
    background_X: pd.DataFrame,
    *,
    num_features: int = 10,
    num_samples: int = DEFAULT_LIME_NUM_SAMPLES,
    target_class: str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Generate a reproducible, bounded LIME local surrogate explanation."""
    spec = DEFAULT_EXPLANATION_REGISTRY.get(ExplanationMethodId.LIME.value)
    compatible, _, reasons = spec.check_compatibility(
        ctx.model_spec, problem_type=ctx.problem_type, estimator=ctx.fitted_estimator
    )
    if not compatible:
        raise ExplainabilityCompatibilityError(
            " ".join(reasons) if reasons else f"Model '{ctx.model_id}' is incompatible with LIME."
        )

    if len(observation_X) != 1:
        raise ExplainabilityCompatibilityError("LIME requires exactly 1 observation.")
    if num_samples < 50 or num_samples > MAX_LIME_NUM_SAMPLES:
        raise ExplainabilityConfigError(
            f"num_samples must be between 50 and {MAX_LIME_NUM_SAMPLES}, got {num_samples}."
        )
    if num_features < 1 or num_features > len(ctx.input_features):
        num_features = min(max(1, num_features), len(ctx.input_features))

    if ctx.task_family == "classification" and not ctx.model_spec.supports_predict_proba:
        raise ExplainabilityCompatibilityError(
            f"Model '{ctx.model_id}' does not expose predict_proba required for LIME classification."
        )

    try:
        lime_tabular = importlib.import_module("lime.lime_tabular")
    except ImportError as exc:
        raise ExplainabilityDependencyError(
            "Optional dependency 'lime' is not installed in this environment. "
            "Core local explanations remain available."
        ) from exc

    # Build numeric representation of original features for LimeTabularExplainer
    feature_names = list(ctx.input_features)
    bg_encoded = background_X[feature_names].copy()
    obs_encoded = observation_X[feature_names].copy()
    categorical_indices: list[int] = []
    categorical_names: dict[int, list[str]] = {}
    inverse_maps: dict[str, list[Any]] = {}

    for idx, col in enumerate(feature_names):
        if not pd.api.types.is_numeric_dtype(bg_encoded[col]):
            categorical_indices.append(idx)
            cats = list(
                dict.fromkeys(
                    bg_encoded[col].astype(str).tolist() + [str(obs_encoded[col].iloc[0])]
                )
            )
            cat_to_id = {val: i for i, val in enumerate(cats)}
            categorical_names[idx] = cats
            inverse_maps[col] = cats
            bg_encoded[col] = bg_encoded[col].astype(str).map(cat_to_id).astype(float)
            obs_encoded[col] = obs_encoded[col].astype(str).map(cat_to_id).astype(float)
        else:
            med = float(pd.to_numeric(bg_encoded[col], errors="coerce").median())
            if not np.isfinite(med):
                med = 0.0
            bg_encoded[col] = (
                pd.to_numeric(bg_encoded[col], errors="coerce").fillna(med).astype(float)
            )
            obs_encoded[col] = (
                pd.to_numeric(obs_encoded[col], errors="coerce").fillna(med).astype(float)
            )

    def _reconstruct_df(arr: np.ndarray) -> pd.DataFrame:
        df_out = pd.DataFrame(arr, columns=feature_names)
        for col, cats in inverse_maps.items():
            df_out[col] = (
                df_out[col].round().astype(int).clip(0, len(cats) - 1).map(lambda i, c=cats: c[i])
            )
        return df_out

    def _predict_fn(arr: np.ndarray) -> np.ndarray:
        df_in = _reconstruct_df(arr)
        if ctx.task_family == "classification":
            proba = ctx.predict_proba_original(df_in)
            if proba is None:
                raise ExplainabilityCompatibilityError("predict_proba unavailable.")
            return proba
        return ctx.predict_original(df_in).astype(float)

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

    try:
        explainer = lime_tabular.LimeTabularExplainer(
            training_data=bg_encoded.to_numpy(dtype=float),
            feature_names=feature_names,
            categorical_features=categorical_indices or None,
            categorical_names=categorical_names or None,
            class_names=list(ctx.class_names) if ctx.task_family == "classification" else None,
            mode="classification" if ctx.task_family == "classification" else "regression",
            random_state=random_state,
        )
        if ctx.task_family == "classification":
            exp = explainer.explain_instance(
                obs_encoded.to_numpy(dtype=float)[0],
                _predict_fn,
                labels=(class_idx,),
                num_features=num_features,
                num_samples=num_samples,
            )
            pairs = exp.as_list(label=class_idx)
            local_pred = (
                sanitize_float(exp.local_pred[0])
                if hasattr(exp, "local_pred") and len(exp.local_pred) > 0
                else None
            )
            intercept_val = (
                sanitize_float(exp.intercept.get(class_idx)) if hasattr(exp, "intercept") else None
            )
        else:
            exp = explainer.explain_instance(
                obs_encoded.to_numpy(dtype=float)[0],
                _predict_fn,
                num_features=num_features,
                num_samples=num_samples,
            )
            pairs = exp.as_list()
            local_pred = (
                sanitize_float(exp.local_pred[0])
                if hasattr(exp, "local_pred") and len(exp.local_pred) > 0
                else None
            )
            intercept_val = sanitize_float(exp.intercept[0]) if hasattr(exp, "intercept") else None
    except Exception as exc:
        raise ExplainabilityExecutionError(f"LIME explanation failed: {exc}") from exc

    fidelity_r2 = sanitize_float(getattr(exp, "score", None))
    rules = [
        {
            "rule": str(rule_text),
            "weight": round(sanitize_float(weight) or 0.0, 6),
            "direction": "positive" if weight > 0 else ("negative" if weight < 0 else "neutral"),
        }
        for rule_text, weight in pairs
    ]

    output_space = (
        ExplanationOutputSpace.PROBABILITY.value
        if ctx.task_family == "classification"
        else ExplanationOutputSpace.RAW_PREDICTION.value
    )

    return {
        "method": ExplanationMethodId.LIME.value,
        "display_name": spec.display_name,
        "is_local_surrogate": True,
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "output_space": output_space,
        "target_class": resolved_class,
        "surrogate_fidelity_r2": fidelity_r2,
        "surrogate_intercept": intercept_val,
        "surrogate_local_prediction": local_pred,
        "num_samples": num_samples,
        "num_features": num_features,
        "random_state": random_state,
        "rules": rules,
        "limitations": list(spec.limitations),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
