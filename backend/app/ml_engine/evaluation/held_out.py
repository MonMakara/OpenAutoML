"""Controlled, immutable final held-out test evaluation protocol and reuse tracking."""

import hashlib
import json
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.evaluation.common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    EVALUATION_SCHEMA_VERSION,
    HELD_OUT_GOVERNANCE_NOTE,
    MAX_BOOTSTRAP_SAMPLES,
    TEST_REUSE_WARNING_TEMPLATE,
    CalibrationMethod,
    EvaluationSourceType,
)
from app.ml_engine.evaluation.exceptions import HeldOutEvaluationError
from app.ml_engine.evaluation.predictions import (
    EvaluationPredictionOutput,
    generate_trusted_predictions,
)
from app.ml_engine.evaluation.sources import (
    EvaluationProvenance,
    resolve_partition_indices,
    utc_iso_now,
)
from app.ml_engine.training.classification.metrics import compute_classification_metrics
from app.ml_engine.training.regression.metrics import compute_regression_metrics


class HeldOutEvaluationConfig(BaseModel):
    """Locked configuration for controlled final held-out test evaluation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = EVALUATION_SCHEMA_VERSION
    confirmed_final_evaluation: bool = False
    decision_threshold: float | None = Field(default=None)
    threshold_score_type: str = Field(default="probability")
    calibration_method: CalibrationMethod = CalibrationMethod.NONE
    averaging: str | None = Field(default=None)
    include_bootstrap_ci: bool = False
    bootstrap_samples: int = Field(
        default=DEFAULT_BOOTSTRAP_SAMPLES, ge=50, le=MAX_BOOTSTRAP_SAMPLES
    )
    random_state: int = Field(default=42, ge=0, le=2_147_483_647)


def compute_evaluation_fingerprint(
    *,
    dataset_id: str,
    dataset_checksum: str,
    split_id: str,
    artifact_id: str,
    evaluation_source: EvaluationSourceType | str,
    evaluation_config: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 idempotency key for equivalent evaluation requests."""
    canonical = {
        "dataset_id": str(dataset_id),
        "dataset_checksum": str(dataset_checksum),
        "split_id": str(split_id),
        "artifact_id": str(artifact_id),
        "evaluation_source": EvaluationSourceType(str(evaluation_source)).value,
        "evaluation_config": evaluation_config,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def build_test_reuse_summary(
    prior_evaluations: list[dict[str, Any]],
    *,
    split_id: str,
) -> dict[str, Any]:
    """Track prior held-out evaluations on the same (dataset, split) across all runs."""
    prior_count = len(prior_evaluations)
    previously_evaluated = prior_count > 0
    warning = (
        TEST_REUSE_WARNING_TEMPLATE.format(split_id=split_id, prior_count=prior_count)
        if previously_evaluated
        else None
    )
    return {
        "split_id": split_id,
        "prior_evaluation_count": prior_count,
        "previously_evaluated": previously_evaluated,
        "warning": warning,
        "governance_note": HELD_OUT_GOVERNANCE_NOTE,
        "prior_evaluations": [
            {
                "evaluation_id": item.get("evaluation_id") or item.get("id"),
                "artifact_id": item.get("artifact_id"),
                "model_id": item.get("model_id"),
                "training_run_id": item.get("training_run_id"),
                "optimization_run_id": item.get("optimization_run_id"),
                "evaluated_at": item.get("evaluated_at") or item.get("created_at"),
            }
            for item in prior_evaluations
        ],
    }


def execute_controlled_held_out_evaluation(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    *,
    dataset_id: str,
    dataset_checksum: str,
    experiment_id: str,
    experiment_snapshot_id: str | None,
    split_id: str,
    split_manifest: dict[str, Any],
    artifact_id: str,
    target_column: str,
    problem_type: str,
    config: HeldOutEvaluationConfig,
    prior_test_evaluations: list[dict[str, Any]] | None = None,
    calibrator: Any = None,
) -> dict[str, Any]:
    """Execute final evaluation on the locked held-out test partition without any refitting."""
    if not config.confirmed_final_evaluation:
        raise HeldOutEvaluationError(
            "Explicit user confirmation (confirmed_final_evaluation=True) is required before "
            "evaluating on the locked held-out test partition."
        )

    test_indices = resolve_partition_indices(split_manifest, EvaluationSourceType.HELD_OUT_TEST)

    preds: EvaluationPredictionOutput = generate_trusted_predictions(
        bundle,
        df,
        test_indices,
        target_column=target_column,
        problem_type=problem_type,
        expected_dataset_checksum=dataset_checksum,
        decision_threshold=config.decision_threshold,
        threshold_score_type=config.threshold_score_type,
        calibrator=calibrator,
    )

    if preds.task_family == "regression":
        metrics = compute_regression_metrics(preds.y_true, preds.y_pred)
    else:
        metrics = compute_classification_metrics(
            preds.y_true,
            preds.y_pred,
            label_manager=bundle["label_manager"],
            y_proba=preds.y_proba,
            decision_scores=preds.decision_scores,
            averaging=config.averaging,
        )

    reuse_summary = build_test_reuse_summary(
        list(prior_test_evaluations or []),
        split_id=split_id,
    )

    config_dump = config.model_dump(mode="json")
    fingerprint = compute_evaluation_fingerprint(
        dataset_id=dataset_id,
        dataset_checksum=dataset_checksum,
        split_id=split_id,
        artifact_id=artifact_id,
        evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
        evaluation_config=config_dump,
    )

    provenance = EvaluationProvenance(
        evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
        dataset_id=dataset_id,
        dataset_checksum=dataset_checksum,
        experiment_id=experiment_id,
        experiment_snapshot_id=experiment_snapshot_id,
        split_id=split_id,
        artifact_id=artifact_id,
        problem_type=problem_type,
        evaluation_config=config_dump,
        n_observations=int(len(test_indices)),
        unique_observations=int(len(test_indices)),
        is_repeated_cv=False,
        repeat_count=1,
        evaluated_at=utc_iso_now(),
    )

    warnings = list(preds.warnings)
    if reuse_summary["warning"]:
        warnings.append(reuse_summary["warning"])

    return {
        "fingerprint": fingerprint,
        "provenance": provenance.model_dump(mode="json"),
        "metrics": metrics,
        "predictions": preds,
        "test_reuse_summary": reuse_summary,
        "governance_note": HELD_OUT_GOVERNANCE_NOTE,
        "warnings": warnings,
        "immutable": True,
    }
