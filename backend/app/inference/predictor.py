"""Shared zero-refit fitted-pipeline prediction engine for classification & regression (Steps 5-7)."""

from __future__ import annotations

from datetime import UTC, datetime
import math
import time
from typing import Any

import numpy as np
import pandas as pd

from app.inference.exceptions import InferenceArtifactError, InferenceError
from app.inference.input_schema import PredictionInputSchema
from app.inference.input_validation import (
    build_single_row_dataframe,
    validate_single_record,
)
from app.inference.model_resolver import ResolvedModelContext
from app.inference.warnings import (
    INDIVIDUAL_PREDICTION_RELIABILITY_NOTE,
    evaluate_record_warnings,
)
from app.ml_engine.evaluation.predictions import _align_probabilities_to_label_manager
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.common import is_regression_problem

PROBABILITY_INTERPRETATION_NOTE = (
    "Predicted probabilities reflect the fitted model's estimated class likelihoods "
    "(calibrated only when probability_source='calibrated_proba') and do NOT guarantee "
    "individual prediction correctness."
)


def _safe_float(val: Any) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise InferenceError("Model produced a non-finite numerical output (NaN or Infinity).")
    return f


def _extract_estimator_classes(pipeline: Any) -> np.ndarray | None:
    est = getattr(pipeline, "estimator", None)
    if est is not None and hasattr(est, "classes_"):
        return np.asarray(est.classes_)
    if hasattr(pipeline, "classes_"):
        return np.asarray(pipeline.classes_)
    return None


def predict_dataframe(
    X_df: pd.DataFrame,
    *,
    ctx: ResolvedModelContext,
    bundle: dict[str, Any],
    schema: PredictionInputSchema,
    decision_threshold_override: float | None = None,
) -> list[dict[str, Any]]:
    """Execute zero-refit inference on a validated, column-ordered DataFrame.

    Returns one structured prediction payload per input row in exact input row order.
    Never calls fit(), never applies training-only resampling, and never drops rows.
    """
    pipeline = bundle.get("pipeline")
    if pipeline is None or not hasattr(pipeline, "predict"):
        raise InferenceArtifactError(
            "Loaded model bundle does not expose a fitted predict() pipeline."
        )

    if len(X_df) == 0:
        return []

    ordered_df = X_df[schema.feature_names].copy()
    task_family = "regression" if is_regression_problem(ctx.problem_type) else "classification"
    ts = datetime.now(UTC).isoformat()

    t0 = time.perf_counter()
    if task_family == "regression":
        raw_preds = np.asarray(pipeline.predict(ordered_df), dtype=np.float64).ravel()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(raw_preds) != len(ordered_df):
            raise InferenceError(
                f"Pipeline output length ({len(raw_preds)}) does not match input rows ({len(ordered_df)})."
            )
        meta = bundle.get("metadata") or {}
        target_meta = meta.get("target_metadata") or {}
        transform_method = str(
            meta.get("target_transform_method")
            or getattr(pipeline, "target_transform_method", None)
            or "none"
        )
        target_units = target_meta.get("units") if isinstance(target_meta, dict) else None

        outputs: list[dict[str, Any]] = []
        for val in raw_preds:
            pred_val = _safe_float(val)
            outputs.append(
                {
                    "model_version_id": ctx.model_version_id,
                    "artifact_id": ctx.artifact_id,
                    "artifact_checksum": ctx.artifact_checksum,
                    "problem_type": ctx.problem_type,
                    "prediction_type": "point_prediction",
                    "target_column": ctx.target_column,
                    "target_units": target_units,
                    "target_transform_method": transform_method,
                    "prediction": pred_val,
                    "prediction_intervals": None,
                    "timestamp": ts,
                    "duration_ms": round(elapsed_ms / max(len(raw_preds), 1), 3),
                    "reliability_note": INDIVIDUAL_PREDICTION_RELIABILITY_NOTE,
                }
            )
        return outputs

    # --- Classification (binary & multiclass) ---
    label_manager = bundle.get("label_manager")
    if not isinstance(label_manager, TargetLabelManager):
        raise InferenceArtifactError(
            "Classification model bundle is missing a valid fitted TargetLabelManager."
        )
    classes = [str(c) for c in label_manager.classes_]
    n_classes = len(classes)
    est_classes = _extract_estimator_classes(pipeline)

    raw_preds = np.asarray(pipeline.predict(ordered_df)).ravel()
    if len(raw_preds) != len(ordered_df):
        raise InferenceError(
            f"Pipeline output length ({len(raw_preds)}) does not match input rows ({len(ordered_df)})."
        )

    estimator_proba: np.ndarray | None = None
    if hasattr(pipeline, "predict_proba"):
        try:
            raw_p = pipeline.predict_proba(ordered_df)
            estimator_proba = _align_probabilities_to_label_manager(
                raw_p, estimator_classes=est_classes, n_classes=n_classes
            )
        except Exception:  # noqa: BLE001
            estimator_proba = None

    # Optional genuine fitted calibrator if persisted in bundle (never fabricated)
    calibrated_proba: np.ndarray | None = None
    calibrator = bundle.get("calibrator")
    if (
        calibrator is not None
        and estimator_proba is not None
        and hasattr(calibrator, "predict_proba")
    ):
        try:
            raw_cal = calibrator.predict_proba(ordered_df)
            calibrated_proba = _align_probabilities_to_label_manager(
                raw_cal, estimator_classes=est_classes, n_classes=n_classes
            )
        except Exception:  # noqa: BLE001
            calibrated_proba = None

    decision_scores: np.ndarray | None = None
    if hasattr(pipeline, "decision_function"):
        try:
            decision_scores = np.asarray(pipeline.decision_function(ordered_df), dtype=np.float64)
        except Exception:  # noqa: BLE001
            decision_scores = None

    active_proba = calibrated_proba if calibrated_proba is not None else estimator_proba
    prob_source: str | None = (
        "calibrated_proba"
        if calibrated_proba is not None
        else ("estimator_predict_proba" if estimator_proba is not None else None)
    )

    # Threshold application for binary classification
    is_binary = ctx.problem_type == "binary_classification" or n_classes == 2
    positive_index = 1 if is_binary and n_classes == 2 else None
    positive_class = classes[positive_index] if positive_index is not None else None
    effective_threshold = (
        decision_threshold_override
        if decision_threshold_override is not None
        else ctx.decision_threshold
    )
    threshold_applied: float | None = None
    final_encoded = np.asarray(raw_preds, dtype=int)

    if is_binary and n_classes == 2 and effective_threshold is not None:
        thr = _safe_float(effective_threshold)
        score_type = ctx.threshold_score_type or "probability"
        if score_type == "probability" and active_proba is not None:
            if not (0.0 <= thr <= 1.0):
                raise InferenceError("Probability decision threshold must be between 0.0 and 1.0.")
            final_encoded = (active_proba[:, 1] >= thr).astype(int)
            threshold_applied = thr
        elif score_type == "decision_function" and decision_scores is not None:
            scores_1d = decision_scores.ravel()
            final_encoded = (scores_1d >= thr).astype(int)
            threshold_applied = thr

    decoded_labels = [str(lbl) for lbl in label_manager.inverse_transform(final_encoded)]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results: list[dict[str, Any]] = []
    for idx in range(len(ordered_df)):
        est_prob_map: dict[str, float] | None = None
        if estimator_proba is not None:
            est_prob_map = {
                classes[c]: round(_safe_float(estimator_proba[idx, c]), 6) for c in range(n_classes)
            }
        cal_prob_map: dict[str, float] | None = None
        if calibrated_proba is not None:
            cal_prob_map = {
                classes[c]: round(_safe_float(calibrated_proba[idx, c]), 6)
                for c in range(n_classes)
            }
        active_prob_map = cal_prob_map if cal_prob_map is not None else est_prob_map

        dec_val: float | dict[str, float] | None = None
        if decision_scores is not None:
            if decision_scores.ndim == 1:
                dec_val = round(_safe_float(decision_scores[idx]), 6)
            elif decision_scores.ndim == 2 and decision_scores.shape[1] == n_classes:
                dec_val = {
                    classes[c]: round(_safe_float(decision_scores[idx, c]), 6)
                    for c in range(n_classes)
                }

        results.append(
            {
                "model_version_id": ctx.model_version_id,
                "artifact_id": ctx.artifact_id,
                "artifact_checksum": ctx.artifact_checksum,
                "problem_type": ctx.problem_type,
                "target_column": ctx.target_column,
                "prediction": decoded_labels[idx],
                "predicted_class_index": int(final_encoded[idx]),
                "classes": classes,
                "positive_class": positive_class,
                "probabilities": active_prob_map,
                "estimator_probabilities": est_prob_map,
                "calibrated_probabilities": cal_prob_map,
                "probability_source": prob_source,
                "decision_score": dec_val,
                "decision_threshold_applied": threshold_applied,
                "timestamp": ts,
                "duration_ms": round(elapsed_ms / max(len(ordered_df), 1), 3),
                "probability_note": PROBABILITY_INTERPRETATION_NOTE if active_prob_map else None,
                "reliability_note": INDIVIDUAL_PREDICTION_RELIABILITY_NOTE,
            }
        )
    return results


def predict_single_record(
    raw_features: dict[str, Any],
    *,
    ctx: ResolvedModelContext,
    bundle: dict[str, Any],
    schema: PredictionInputSchema,
    extra_columns_policy: str = "reject_unknown",
    decision_threshold_override: float | None = None,
) -> dict[str, Any]:
    """Validate, warn, and predict for one raw user feature dictionary."""
    validated = validate_single_record(
        raw_features,
        schema,
        extra_columns_policy=extra_columns_policy,
        raise_on_error=True,
    )
    warnings = evaluate_record_warnings(
        validated.cleaned_values,
        schema,
        ignored_extra_fields=validated.ignored_extra_fields,
    )
    for dep_warn in ctx.dependency_warnings:
        warnings.append(
            {
                "code": "DEPENDENCY_VERSION_DRIFT",
                "field": None,
                "severity": "info",
                "message": dep_warn,
            }
        )

    row_df = build_single_row_dataframe(validated.cleaned_values, schema)
    pred = predict_dataframe(
        row_df,
        ctx=ctx,
        bundle=bundle,
        schema=schema,
        decision_threshold_override=decision_threshold_override,
    )[0]
    pred["warnings"] = warnings
    return pred
