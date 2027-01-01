"""Tests for prediction input schema derivation from fitted pipelines (Step 3)."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import ResolvedModelContext
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline


def test_derive_prediction_input_schema_separates_original_and_transformed_features() -> None:
    df = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 50.0, 25.0, 35.0],
            "plan": ["basic", "pro", "enterprise", "basic", "pro", "enterprise"],
            "churn": [0, 1, 0, 1, 0, 1],
        }
    )
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["age", "plan"],
        target_column="churn",
        preprocessing_config=None,
    )
    pipe.fit(df[["age", "plan"]], df["churn"].to_numpy())

    ctx = ResolvedModelContext(
        model_version_id="mv-schema-1",
        registered_model_id="rm-1",
        registered_model_name="Churn",
        version_number=1,
        lifecycle_state="validated",
        resolution_source="version_id",
        artifact_id="art-1",
        artifact_source="training",
        artifact_storage_key="a" * 32 + ".joblib",
        artifact_checksum="b" * 64,
        experiment_id="exp-1",
        dataset_id="ds-1",
        dataset_checksum="c" * 64,
        split_id="s-1",
        model_id="logistic_regression",
        model_display_name="Logistic Regression",
        problem_type="binary_classification",
        target_column="churn",
        input_features=("age", "plan"),
    )
    bundle = {
        "task_family": "classification",
        "pipeline": pipe,
        "metadata": {
            "input_features": ["age", "plan"],
            "output_features": list(pipe.output_features_),
        },
    }
    dataset_schema = {
        "columns": [
            {"name": "age", "inferred_type": "numerical"},
            {"name": "plan", "inferred_type": "categorical"},
            {"name": "churn", "inferred_type": "categorical"},
        ],
        "numerical_summary": {
            "age": {"min": 20.0, "max": 50.0, "mean": 33.33, "std": 10.8},
        },
    }

    schema = derive_prediction_input_schema(ctx, bundle, dataset_schema=dataset_schema)
    payload = schema.to_dict()

    # Target column must NEVER appear in original_input_features
    assert schema.feature_names == ["age", "plan"]
    assert "churn" not in schema.feature_names

    by_name = schema.by_name()
    assert by_name["age"].data_type == "numerical"
    assert by_name["age"].observed_min == 20.0
    assert by_name["age"].observed_max == 50.0
    assert by_name["plan"].data_type == "categorical"
    assert set(by_name["plan"].allowed_categories or []) == {"basic", "enterprise", "pro"}
    assert len(schema.transformed_estimator_features) >= 4
    assert "NOT enforced as hard prediction boundaries" in payload["range_policy_note"]
    assert set(payload["synthetic_example"].keys()) == {"age", "plan"}
