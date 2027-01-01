"""Tests for evidence-based prediction input scope and range warnings (Step 8)."""

from __future__ import annotations

import numpy as np

from app.inference.input_schema import FeatureFieldSpec, PredictionInputSchema
from app.inference.warnings import (
    INDIVIDUAL_PREDICTION_RELIABILITY_NOTE,
    evaluate_record_warnings,
)


def test_evidence_based_warnings_detect_out_of_range_extreme_missing_and_unseen_category() -> None:
    schema = PredictionInputSchema(
        model_version_id="mv-w-1",
        artifact_id="art-1",
        problem_type="regression",
        target_column="price",
        original_input_features=[
            FeatureFieldSpec(
                name="sqft",
                position=0,
                data_type="numerical",
                observed_min=500.0,
                observed_max=4000.0,
                observed_mean=1800.0,
                observed_std=400.0,
            ),
            FeatureFieldSpec(
                name="rooms",
                position=1,
                data_type="numerical",
                missing_value_handling="median_imputation",
            ),
            FeatureFieldSpec(
                name="zone",
                position=2,
                data_type="categorical",
                allowed_categories=["urban", "suburban"],
                unknown_category_behavior="ignore",
            ),
        ],
        generated_preprocessing_features=[],
        transformed_estimator_features=[],
    )

    warnings = evaluate_record_warnings(
        {"sqft": 9500.0, "rooms": np.nan, "zone": "rural"},
        schema,
        ignored_extra_fields=["note_col"],
    )
    codes = {w["code"] for w in warnings}
    assert {
        "ABOVE_OBSERVED_TRAINING_RANGE",
        "EXTREME_NUMERICAL_VALUE",
        "MISSING_INPUT_VALUE",
        "UNSEEN_CATEGORY",
        "IGNORED_EXTRA_COLUMNS",
    } <= codes
    assert "do not guarantee" in INDIVIDUAL_PREDICTION_RELIABILITY_NOTE.lower()
