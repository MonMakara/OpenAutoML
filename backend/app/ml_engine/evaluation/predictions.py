"""Trusted pipeline prediction integration without refitting preprocessing or estimators."""

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from app.ml_engine.evaluation.common import ARTIFACT_TRUST_NOTE, MAX_EVAL_OBSERVATIONS
from app.ml_engine.evaluation.exceptions import (
    ArtifactValidationError,
    EvaluationCompatibilityError,
    EvaluationExecutionError,
)
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.common import is_regression_problem
from app.ml_engine.training.regression.target import validate_and_extract_regression_target


@dataclass
class EvaluationPredictionOutput:
    """Structured predictions generated from a verified internal OpenAutoML pipeline artifact."""

    task_family: str  # "classification" | "regression"
    problem_type: str
    row_indices: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    inference_duration_seconds: float
    y_true_raw: list[Any] = field(default_factory=list)
    y_pred_raw: list[Any] = field(default_factory=list)
    y_proba: np.ndarray | None = None
    decision_scores: np.ndarray | None = None
    classes: list[str] = field(default_factory=list)
    positive_label: str | None = None
    positive_index: int | None = None
    probability_source: str | None = None  # "predict_proba" | "calibrated_proba" | None
    decision_threshold_applied: float | None = None
    threshold_score_type: str | None = None
    target_transform_method: str = "none"
    input_features: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    trust_note: str = ARTIFACT_TRUST_NOTE


def validate_artifact_bundle_compatibility(
    bundle: dict[str, Any],
    *,
    df: pd.DataFrame,
    expected_dataset_checksum: str | None = None,
    expected_problem_type: str | None = None,
    expected_target_column: str | None = None,
) -> list[str]:
    """Verify artifact schema, task family, dataset checksum, feature columns & version match."""
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "metadata" not in bundle:
        raise ArtifactValidationError(
            "Model artifact bundle is missing required 'pipeline' or 'metadata' sections."
        )

    metadata = bundle["metadata"]
    pipeline = bundle["pipeline"]
    if not isinstance(metadata, dict):
        raise ArtifactValidationError("Model artifact metadata is malformed.")

    warnings: list[str] = []
    task_family = str(bundle.get("task_family") or metadata.get("task_family") or "")
    if task_family not in {"classification", "regression"}:
        raise ArtifactValidationError(f"Unsupported artifact task_family '{task_family}'.")

    if expected_problem_type is not None:
        exp_family = (
            "regression" if is_regression_problem(expected_problem_type) else "classification"
        )
        if task_family != exp_family:
            raise EvaluationCompatibilityError(
                f"Artifact task family '{task_family}' does not match experiment task '{exp_family}'."
            )

    art_checksum = metadata.get("dataset_checksum")
    if expected_dataset_checksum and art_checksum and art_checksum != expected_dataset_checksum:
        raise ArtifactValidationError(
            "Artifact dataset checksum does not match the current dataset checksum."
        )

    input_features = list(metadata.get("input_features") or [])
    if not input_features:
        raise ArtifactValidationError(
            "Artifact metadata is missing expected input_features schema."
        )

    if expected_target_column and expected_target_column in input_features:
        raise ArtifactValidationError(
            f"Target column '{expected_target_column}' must never be present in artifact features."
        )

    missing_cols = [c for c in input_features if c not in df.columns]
    if missing_cols:
        raise EvaluationCompatibilityError(
            f"Evaluation dataset is missing required feature column(s): {', '.join(missing_cols)}."
        )

    if not hasattr(pipeline, "predict"):
        raise ArtifactValidationError("Loaded artifact pipeline does not expose predict().")

    if task_family == "classification":
        if not isinstance(bundle.get("label_manager"), TargetLabelManager):
            raise ArtifactValidationError(
                "Classification artifact bundle is missing a valid fitted TargetLabelManager."
            )

    # Non-fatal dependency drift check
    saved_deps = metadata.get("dependency_versions") or {}
    saved_sk = saved_deps.get("scikit-learn") or saved_deps.get("sklearn")
    if saved_sk and saved_sk != sklearn.__version__:
        warnings.append(
            f"Artifact was fitted with scikit-learn {saved_sk}, evaluating under "
            f"{sklearn.__version__}."
        )

    return warnings


def _align_probabilities_to_label_manager(
    raw_proba: np.ndarray,
    *,
    estimator_classes: np.ndarray | None,
    n_classes: int,
) -> np.ndarray:
    """Ensure probability columns align strictly with [0, ..., n_classes - 1]."""
    arr = np.asarray(raw_proba, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([1.0 - arr, arr])
    if estimator_classes is None:
        if arr.shape[1] != n_classes:
            raise EvaluationExecutionError(
                f"Probability column count ({arr.shape[1]}) does not match expected classes "
                f"({n_classes})."
            )
        return arr

    aligned = np.zeros((arr.shape[0], n_classes), dtype=np.float64)
    for col_idx, cls_val in enumerate(estimator_classes):
        ci = int(cls_val)
        if 0 <= ci < n_classes:
            aligned[:, ci] = arr[:, col_idx]
    return aligned


def generate_trusted_predictions(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    row_indices: list[int] | np.ndarray,
    *,
    target_column: str,
    problem_type: str,
    expected_dataset_checksum: str | None = None,
    decision_threshold: float | None = None,
    threshold_score_type: str = "probability",
    calibrator: Any = None,
) -> EvaluationPredictionOutput:
    """Generate evaluation predictions strictly via transform/predict (never refitting)."""
    warnings = validate_artifact_bundle_compatibility(
        bundle,
        df=df,
        expected_dataset_checksum=expected_dataset_checksum,
        expected_problem_type=problem_type,
        expected_target_column=target_column,
    )

    idx_arr = np.asarray(row_indices, dtype=int).ravel()
    if len(idx_arr) == 0:
        raise EvaluationCompatibilityError("Evaluation partition contains zero observations.")
    if len(idx_arr) > MAX_EVAL_OBSERVATIONS:
        raise EvaluationCompatibilityError(
            f"Evaluation partition ({len(idx_arr)} rows) exceeds maximum limit "
            f"({MAX_EVAL_OBSERVATIONS})."
        )
    if int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= len(df):
        raise EvaluationCompatibilityError("Split manifest contains out-of-bounds row indices.")

    if target_column not in df.columns:
        raise EvaluationCompatibilityError(f"Target column '{target_column}' not found in dataset.")

    metadata = bundle["metadata"]
    pipeline = bundle["pipeline"]
    input_features = list(metadata["input_features"])
    task_family = str(bundle.get("task_family") or metadata.get("task_family"))

    X_eval = df.iloc[idx_arr][input_features].copy()
    y_series = df.iloc[idx_arr][target_column]

    t0 = time.perf_counter()
    if task_family == "regression":
        y_info = validate_and_extract_regression_target(
            y_series,
            target_column=target_column,
            require_non_constant=False,
            min_observations=1,
        )
        try:
            y_pred = np.asarray(pipeline.predict(X_eval), dtype=np.float64).ravel()
        except Exception as exc:
            raise EvaluationExecutionError(f"Regression prediction failed: {exc}") from exc

        elapsed = round(time.perf_counter() - t0, 6)
        if not np.all(np.isfinite(y_pred)):
            raise EvaluationExecutionError(
                "Regression pipeline produced non-finite (NaN or Infinity) predictions."
            )
        return EvaluationPredictionOutput(
            task_family="regression",
            problem_type=problem_type,
            row_indices=idx_arr,
            y_true=y_info.values,
            y_pred=y_pred,
            inference_duration_seconds=elapsed,
            y_true_raw=[float(v) for v in y_info.values],
            y_pred_raw=[float(v) for v in y_pred],
            target_transform_method=str(metadata.get("target_transform_method") or "none"),
            input_features=input_features,
            warnings=warnings,
        )

    # Classification path
    label_manager: TargetLabelManager = bundle["label_manager"]
    try:
        y_true = label_manager.transform(y_series)
    except Exception as exc:
        raise EvaluationCompatibilityError(
            f"Evaluation target contains unseen or invalid class labels: {exc}"
        ) from exc

    n_classes = len(label_manager.classes_)
    try:
        y_pred = np.asarray(pipeline.predict(X_eval), dtype=int).ravel()
    except Exception as exc:
        raise EvaluationExecutionError(f"Classification prediction failed: {exc}") from exc

    y_proba: np.ndarray | None = None
    probability_source: str | None = None
    decision_scores: np.ndarray | None = None

    est_classes = getattr(getattr(pipeline, "estimator", None), "classes_", None)
    if hasattr(pipeline, "predict_proba"):
        try:
            raw_p = pipeline.predict_proba(X_eval)
            if raw_p is not None:
                y_proba = _align_probabilities_to_label_manager(
                    raw_p, estimator_classes=est_classes, n_classes=n_classes
                )
                if np.all(np.isfinite(y_proba)):
                    probability_source = "predict_proba"
                else:
                    y_proba = None
                    warnings.append("Estimator predict_proba returned non-finite values; ignored.")
        except Exception:  # noqa: BLE001
            y_proba = None

    if hasattr(pipeline, "decision_function"):
        try:
            raw_d = pipeline.decision_function(X_eval)
            if raw_d is not None:
                d_arr = np.asarray(raw_d, dtype=np.float64)
                if np.all(np.isfinite(d_arr)):
                    decision_scores = d_arr
        except Exception:  # noqa: BLE001
            decision_scores = None

    # Optional development-fitted calibrator (never fitted here!)
    if calibrator is not None:
        try:
            cal_probs = calibrator.transform_scores(
                y_proba=y_proba, decision_scores=decision_scores
            )
            if cal_probs is not None and np.all(np.isfinite(cal_probs)):
                y_proba = _align_probabilities_to_label_manager(
                    cal_probs, estimator_classes=None, n_classes=n_classes
                )
                probability_source = "calibrated_proba"
        except Exception as exc:
            raise EvaluationExecutionError(
                f"Failed to apply development-fitted calibrator during evaluation: {exc}"
            ) from exc

    applied_threshold: float | None = None
    applied_score_type: str | None = None
    is_binary = n_classes == 2
    pos_idx = label_manager.positive_index_ if label_manager.positive_index_ is not None else 1
    neg_idx = 1 - pos_idx

    if decision_threshold is not None:
        if not is_binary:
            raise EvaluationCompatibilityError(
                "Custom decision_threshold is supported for binary classification only."
            )
        thr = float(decision_threshold)
        if threshold_score_type == "probability":
            if y_proba is None:
                raise EvaluationCompatibilityError(
                    "Probability decision_threshold requested, but estimator has no probabilities."
                )
            y_pred = np.where(y_proba[:, pos_idx] >= thr, pos_idx, neg_idx).astype(int)
            applied_threshold = thr
            applied_score_type = "probability"
        elif threshold_score_type == "decision_score":
            if decision_scores is None:
                raise EvaluationCompatibilityError(
                    "Decision-score threshold requested, but estimator has no decision_function."
                )
            scores_1d = decision_scores.ravel()
            # Align margin orientation if pos_idx == 0
            oriented = scores_1d if pos_idx == 1 else -scores_1d
            y_pred = np.where(oriented >= thr, pos_idx, neg_idx).astype(int)
            applied_threshold = thr
            applied_score_type = "decision_score"
        else:
            raise EvaluationCompatibilityError(
                f"Unsupported threshold_score_type '{threshold_score_type}'."
            )

    elapsed = round(time.perf_counter() - t0, 6)
    y_true_raw = [label_manager.index_to_label_[int(v)] for v in y_true]
    y_pred_raw = [label_manager.index_to_label_[int(v)] for v in y_pred]

    return EvaluationPredictionOutput(
        task_family="classification",
        problem_type=problem_type,
        row_indices=idx_arr,
        y_true=y_true,
        y_pred=y_pred,
        inference_duration_seconds=elapsed,
        y_true_raw=y_true_raw,
        y_pred_raw=y_pred_raw,
        y_proba=y_proba,
        decision_scores=decision_scores,
        classes=list(label_manager.classes_),
        positive_label=label_manager.positive_label_,
        positive_index=label_manager.positive_index_,
        probability_source=probability_source,
        decision_threshold_applied=applied_threshold,
        threshold_score_type=applied_score_type,
        input_features=input_features,
        warnings=warnings,
    )
