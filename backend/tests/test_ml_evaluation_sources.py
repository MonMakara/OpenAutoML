"""Step 2 tests: Evaluation source tracking, provenance compatibility & repeated-CV handling."""

import numpy as np
import pytest

from app.ml_engine.evaluation.common import EvaluationSourceType
from app.ml_engine.evaluation.exceptions import (
    EvaluationCompatibilityError,
    EvaluationSourceError,
)
from app.ml_engine.evaluation.sources import (
    EvaluationProvenance,
    assert_source_allowed_for_purpose,
    check_evaluation_source_compatibility,
    deduplicate_repeated_cv_predictions,
    resolve_partition_indices,
)


def test_partition_resolution_and_purpose_enforcement() -> None:
    manifest = {
        "train_indices": [0, 1, 2, 3],
        "validation_indices": [4, 5],
        "test_indices": [6, 7],
    }
    assert resolve_partition_indices(manifest, EvaluationSourceType.TRAINING_DIAGNOSTICS) == [
        0,
        1,
        2,
        3,
    ]
    assert resolve_partition_indices(manifest, EvaluationSourceType.VALIDATION_PARTITION) == [4, 5]
    assert resolve_partition_indices(manifest, EvaluationSourceType.HELD_OUT_TEST) == [6, 7]

    # Overlapping test indices rejected
    bad_manifest = {"train_indices": [0, 1, 6], "validation_indices": [], "test_indices": [6, 7]}
    with pytest.raises(EvaluationCompatibilityError):
        resolve_partition_indices(bad_manifest, EvaluationSourceType.HELD_OUT_TEST)

    # Missing validation partition rejected cleanly
    no_val = {"train_indices": [0, 1], "validation_indices": [], "test_indices": [2, 3]}
    with pytest.raises(EvaluationSourceError):
        resolve_partition_indices(no_val, EvaluationSourceType.VALIDATION_PARTITION)

    # Never allow held_out_test for model/threshold/calibration selection
    for purpose in ("model_selection", "threshold_selection", "calibration_fitting", "tuning"):
        with pytest.raises(EvaluationSourceError):
            assert_source_allowed_for_purpose(EvaluationSourceType.HELD_OUT_TEST, purpose=purpose)
        with pytest.raises(EvaluationSourceError):
            assert_source_allowed_for_purpose(
                EvaluationSourceType.TRAINING_DIAGNOSTICS, purpose=purpose
            )

    # Never allow training_diagnostics to pose as validation, or validation as final test
    with pytest.raises(EvaluationSourceError):
        assert_source_allowed_for_purpose(
            EvaluationSourceType.TRAINING_DIAGNOSTICS, purpose="validation_reporting"
        )
    with pytest.raises(EvaluationSourceError):
        assert_source_allowed_for_purpose(
            EvaluationSourceType.VALIDATION_PARTITION, purpose="final_test_reporting"
        )


def test_source_compatibility_and_repeated_cv_deduplication() -> None:
    p1 = EvaluationProvenance(
        evaluation_source=EvaluationSourceType.CROSS_VALIDATION,
        dataset_id="ds-1",
        dataset_checksum="abc",
        experiment_id="exp-1",
        split_id="sp-1",
        problem_type="binary_classification",
        n_observations=100,
        unique_observations=100,
    )
    p2 = p1.model_copy(update={"evaluation_source": EvaluationSourceType.HELD_OUT_TEST})
    ok, reasons = check_evaluation_source_compatibility(p1, p2)
    assert ok is False
    assert any("Incompatible evaluation sources" in r for r in reasons)

    # Repeated CV regression predictions aggregated per unique row ID
    dedup = deduplicate_repeated_cv_predictions(
        row_ids=np.array([0, 1, 0, 1]),
        y_true=np.array([10.0, 20.0, 10.0, 20.0]),
        y_pred=np.array([9.0, 19.0, 11.0, 21.0]),
        is_regression=True,
    )
    assert dedup["is_repeated_cv"] is True
    assert dedup["total_fold_predictions"] == 4
    assert dedup["unique_observations"] == 2
    assert np.allclose(dedup["y_pred"], [10.0, 20.0])
    assert "not independent samples" in dedup["dependence_note"]
