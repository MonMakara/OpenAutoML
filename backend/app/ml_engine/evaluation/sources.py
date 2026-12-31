"""Evaluation source tracking, provenance contracts, and repeated-CV observation handling."""

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.evaluation.common import (
    DEVELOPMENT_SOURCES,
    EVALUATION_SCHEMA_VERSION,
    REPEATED_CV_DEPENDENCE_NOTE,
    EvaluationSourceType,
)
from app.ml_engine.evaluation.exceptions import (
    EvaluationCompatibilityError,
    EvaluationSourceError,
)


def utc_iso_now() -> str:
    return datetime.now(UTC).isoformat()


class EvaluationProvenance(BaseModel):
    """Immutable provenance record attached to every evaluation output."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = EVALUATION_SCHEMA_VERSION
    evaluation_source: EvaluationSourceType
    dataset_id: str
    dataset_checksum: str
    experiment_id: str
    experiment_snapshot_id: str | None = None
    split_id: str
    artifact_id: str | None = None
    problem_type: str
    evaluation_config: dict[str, Any] = Field(default_factory=dict)
    n_observations: int = Field(..., ge=0)
    unique_observations: int = Field(..., ge=0)
    is_repeated_cv: bool = False
    repeat_count: int = Field(default=1, ge=1)
    dependence_note: str | None = None
    metric_definitions: dict[str, str] = Field(default_factory=dict)
    evaluated_at: str = Field(default_factory=utc_iso_now)


def resolve_partition_indices(
    split_manifest: dict[str, Any],
    evaluation_source: EvaluationSourceType | str,
) -> list[int]:
    """Return verified row indices for an evaluation source, enforcing zero overlap with test."""
    source = EvaluationSourceType(str(evaluation_source))
    train_ids = [int(i) for i in split_manifest.get("train_indices", [])]
    val_ids = [int(i) for i in split_manifest.get("validation_indices", [])]
    test_ids = [int(i) for i in split_manifest.get("test_indices", [])]

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    if (train_set & test_set) or (val_set & test_set):
        raise EvaluationCompatibilityError(
            "Split manifest has overlapping held-out test indices; aborted to prevent leakage."
        )
    if train_set & val_set:
        raise EvaluationCompatibilityError(
            "Split manifest has overlapping train and validation indices."
        )

    if source == EvaluationSourceType.TRAINING_DIAGNOSTICS:
        if not train_ids:
            raise EvaluationSourceError("Training partition is empty.")
        return train_ids

    if source == EvaluationSourceType.VALIDATION_PARTITION:
        if not val_ids:
            raise EvaluationSourceError(
                "Experiment split does not contain an independent validation partition. "
                "Use cross-validation or out-of-fold evaluation instead of held-out test data."
            )
        return val_ids

    if source == EvaluationSourceType.HELD_OUT_TEST:
        if not test_ids:
            raise EvaluationSourceError("Experiment split does not contain a held-out test set.")
        return test_ids

    if source in (EvaluationSourceType.CROSS_VALIDATION, EvaluationSourceType.OUT_OF_FOLD):
        if not train_ids:
            raise EvaluationSourceError("Development training partition for CV is empty.")
        return train_ids

    raise EvaluationSourceError(f"Unsupported evaluation source '{source}'.")


def assert_source_allowed_for_purpose(
    evaluation_source: EvaluationSourceType | str,
    *,
    purpose: str,
) -> EvaluationSourceType:
    """Strictly prevent conflating training, validation, and held-out test sources."""
    source = EvaluationSourceType(str(evaluation_source))
    normalized = purpose.strip().lower()

    if normalized in {"model_selection", "threshold_selection", "calibration_fitting", "tuning"}:
        if source == EvaluationSourceType.HELD_OUT_TEST:
            raise EvaluationSourceError(
                f"Held-out test partition cannot be used for '{purpose}'. "
                "Use permitted development data (cross-validation or validation partition) only."
            )
        if source == EvaluationSourceType.TRAINING_DIAGNOSTICS:
            raise EvaluationSourceError(
                f"Training partition diagnostics cannot be used for '{purpose}'. "
                "Training scores overestimate generalization performance."
            )
    elif normalized == "validation_reporting":
        if source not in DEVELOPMENT_SOURCES:
            raise EvaluationSourceError(
                f"Evaluation source '{source.value}' cannot be presented as validation performance."
            )
    elif normalized == "final_test_reporting":
        if source != EvaluationSourceType.HELD_OUT_TEST:
            raise EvaluationSourceError(
                f"Final test reporting requires 'held_out_test', received '{source.value}'."
            )
    elif normalized == "diagnostics":
        # All explicit sources are allowed when labeled honestly.
        pass
    else:
        raise EvaluationSourceError(f"Unknown evaluation purpose '{purpose}'.")

    return source


def check_evaluation_source_compatibility(
    left: EvaluationProvenance,
    right: EvaluationProvenance,
) -> tuple[bool, list[str]]:
    """Verify whether two evaluation provenance records can be compared directly."""
    reasons: list[str] = []
    if left.dataset_id != right.dataset_id:
        reasons.append("Different dataset_id values.")
    if left.dataset_checksum != right.dataset_checksum:
        reasons.append("Different dataset_checksum values.")
    if left.problem_type != right.problem_type:
        reasons.append(f"Different problem types ({left.problem_type} vs {right.problem_type}).")
    if left.split_id != right.split_id:
        reasons.append("Different split_id manifests.")
    if left.evaluation_source != right.evaluation_source:
        reasons.append(
            f"Incompatible evaluation sources ({left.evaluation_source.value} vs "
            f"{right.evaluation_source.value}); never mix training, validation, and held-out test."
        )
    if left.is_repeated_cv != right.is_repeated_cv:
        reasons.append("One evaluation uses repeated CV while the other does not.")
    return (len(reasons) == 0, reasons)


def deduplicate_repeated_cv_predictions(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    is_regression: bool,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Handle repeated CV observations explicitly by aggregating per unique row ID.

    Prevents treating M repeats of the same row as M independent samples in diagnostics.
    """
    rids = np.asarray(row_ids, dtype=int).ravel()
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()

    if len(rids) == 0 or len(rids) != len(yt) or len(rids) != len(yp):
        raise EvaluationCompatibilityError(
            "row_ids, y_true, and y_pred must be non-empty arrays of identical length."
        )

    grouped_idx: dict[int, list[int]] = defaultdict(list)
    for pos, rid in enumerate(rids.tolist()):
        grouped_idx[rid].append(pos)

    unique_ids = sorted(grouped_idx.keys())
    max_repeats = max(len(v) for v in grouped_idx.values())
    is_repeated = max_repeats > 1

    if not is_repeated:
        return {
            "row_ids": rids,
            "y_true": yt,
            "y_pred": yp,
            "y_proba": y_proba,
            "total_fold_predictions": int(len(rids)),
            "unique_observations": int(len(unique_ids)),
            "is_repeated_cv": False,
            "max_repeats_per_observation": 1,
            "dependence_note": None,
        }

    agg_true = []
    agg_pred = []
    agg_proba = [] if y_proba is not None else None

    for rid in unique_ids:
        positions = grouped_idx[rid]
        agg_true.append(yt[positions[0]])
        if is_regression:
            agg_pred.append(float(np.mean(yp[positions].astype(np.float64))))
        else:
            if y_proba is not None:
                mean_prob = np.mean(y_proba[positions], axis=0)
                agg_proba.append(mean_prob)
                agg_pred.append(int(np.argmax(mean_prob)))
            else:
                vals, counts = np.unique(yp[positions], return_counts=True)
                agg_pred.append(vals[int(np.argmax(counts))])

    return {
        "row_ids": np.asarray(unique_ids, dtype=int),
        "y_true": np.asarray(agg_true),
        "y_pred": np.asarray(agg_pred),
        "y_proba": np.asarray(agg_proba) if agg_proba is not None else None,
        "total_fold_predictions": int(len(rids)),
        "unique_observations": int(len(unique_ids)),
        "is_repeated_cv": True,
        "max_repeats_per_observation": int(max_repeats),
        "dependence_note": (
            f"{REPEATED_CV_DEPENDENCE_NOTE} Diagnostics aggregated across {max_repeats} repeats "
            f"to {len(unique_ids)} unique observations (from {len(rids)} fold predictions)."
        ),
    }
