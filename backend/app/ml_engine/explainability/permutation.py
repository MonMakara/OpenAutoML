"""Leakage-safe permutation feature importance over original input columns."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY
from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    DEFAULT_PERMUTATION_REPEATS,
    MAX_PERMUTATION_REPEATS,
    NON_CAUSAL_DISCLAIMER,
    ExplanationMethodId,
    sanitize_float,
)
from app.ml_engine.explainability.data_selection import ExplanationDataSelection
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityConfigError,
    ExplainabilityDataError,
    ExplainabilityExecutionError,
)
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY
from app.ml_engine.training.classification.metrics import compute_classification_metrics
from app.ml_engine.training.regression.metrics import compute_regression_metrics


def _score_predictions(
    ctx: ExplainedArtifactContext,
    X_df: pd.DataFrame,
    y_true_raw: pd.Series,
    metric_id: str,
) -> float:
    if ctx.task_family == "classification":
        if ctx.label_manager is None:
            raise ExplainabilityExecutionError(
                "Classification artifact is missing label_manager for metric evaluation."
            )
        y_true = ctx.label_manager.transform(y_true_raw)
        y_pred = ctx.predict_original(X_df)
        y_proba = ctx.predict_proba_original(X_df)
        dec_scores = ctx.decision_function_original(X_df)
        averaging = "binary" if ctx.problem_type == "binary_classification" else "macro"
        result = compute_classification_metrics(
            y_true,
            y_pred,
            label_manager=ctx.label_manager,
            y_proba=y_proba,
            decision_scores=dec_scores,
            averaging=averaging,
        )
        val = (result.get("values") or {}).get(metric_id)
    else:
        y_true = pd.to_numeric(y_true_raw, errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(y_true)):
            raise ExplainabilityDataError("Regression target contains non-finite values.")
        y_pred = ctx.predict_original(X_df).astype(float)
        result = compute_regression_metrics(y_true, y_pred)
        val = (result.get("values") or {}).get(metric_id)

    cleaned = sanitize_float(val)
    if cleaned is None:
        reason = (result.get("unavailable_reasons") or {}).get(metric_id, "Metric unavailable.")
        raise ExplainabilityCompatibilityError(
            f"Metric '{metric_id}' could not be evaluated: {reason}"
        )
    return cleaned


def compute_permutation_importance(
    ctx: ExplainedArtifactContext,
    data_selection: ExplanationDataSelection,
    *,
    metric: str | None = None,
    n_repeats: int = DEFAULT_PERMUTATION_REPEATS,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute permutation importance by shuffling original input columns through the full pipeline."""
    spec = DEFAULT_EXPLANATION_REGISTRY.get(ExplanationMethodId.PERMUTATION_IMPORTANCE.value)
    compatible, _, reasons = spec.check_compatibility(
        ctx.model_spec, problem_type=ctx.problem_type, estimator=ctx.fitted_estimator
    )
    if not compatible:
        raise ExplainabilityCompatibilityError(
            " ".join(reasons)
            if reasons
            else f"Model '{ctx.model_id}' does not support permutation importance."
        )

    if n_repeats < 1 or n_repeats > MAX_PERMUTATION_REPEATS:
        raise ExplainabilityConfigError(
            f"n_repeats must be between 1 and {MAX_PERMUTATION_REPEATS}, got {n_repeats}."
        )

    if data_selection.explain_y is None or len(data_selection.explain_X) < 2:
        raise ExplainabilityDataError(
            "Permutation importance requires labeled evaluation data with at least 2 observations."
        )

    default_metric = "f1" if ctx.task_family == "classification" else "rmse"
    metric_id = metric or default_metric
    metric_spec = METRICS_REGISTRY.get(metric_id)
    if metric_spec is None or ctx.problem_type not in metric_spec.supported_problem_types:
        raise ExplainabilityCompatibilityError(
            f"Metric '{metric_id}' is not supported for problem type '{ctx.problem_type}'."
        )

    X_eval = data_selection.explain_X.copy()
    y_eval = data_selection.explain_y
    baseline_score = _score_predictions(ctx, X_eval, y_eval, metric_id)
    higher_is_better = metric_spec.direction == "maximize"

    rng = np.random.default_rng(random_state)
    n_rows = len(X_eval)
    items: list[dict[str, Any]] = []

    for col in ctx.input_features:
        repeat_importances: list[float] = []
        orig_col = X_eval[col].to_numpy(copy=True)
        for _ in range(n_repeats):
            perm_idx = rng.permutation(n_rows)
            X_perm = X_eval.copy()
            X_perm[col] = orig_col[perm_idx]
            perm_score = _score_predictions(ctx, X_perm, y_eval, metric_id)
            delta = (
                (baseline_score - perm_score) if higher_is_better else (perm_score - baseline_score)
            )
            repeat_importances.append(float(delta))

        arr = np.asarray(repeat_importances, dtype=float)
        mean_imp = sanitize_float(np.mean(arr)) or 0.0
        std_imp = sanitize_float(np.std(arr, ddof=0)) or 0.0
        items.append(
            {
                "feature": col,
                "importance_mean": round(mean_imp, 6),
                "importance_std": round(std_imp, 6),
                "repeats": [round(float(v), 6) for v in repeat_importances],
            }
        )

    items.sort(key=lambda item: item["importance_mean"], reverse=True)
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank

    return {
        "method": ExplanationMethodId.PERMUTATION_IMPORTANCE.value,
        "display_name": spec.display_name,
        "model_id": ctx.model_id,
        "model_display_name": ctx.display_name,
        "problem_type": ctx.problem_type,
        "metric": metric_id,
        "metric_direction": metric_spec.direction,
        "baseline_score": round(baseline_score, 6),
        "n_repeats": n_repeats,
        "random_state": random_state,
        "evaluation_data_source": {
            "partition": data_selection.explain_partition,
            "sample_size": data_selection.explain_sample_size,
            "original_count": data_selection.explain_original_count,
            "held_out_test_excluded": data_selection.held_out_test_excluded,
        },
        "importances": items,
        "limitations": list(spec.limitations),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
