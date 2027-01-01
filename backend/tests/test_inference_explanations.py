"""Tests for local prediction explanation integration reusing Milestone 10 XAI (Step 14)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.inference.explanations import explain_single_prediction
from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import ResolvedModelContext
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline


def test_local_prediction_explanation_preserves_artifact_lineage_and_disclosures(
    tmp_path: Path,
) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'xai_inf.db'}",
        storage_dir=tmp_path / "storage",
    )
    db = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()

    df = pd.DataFrame(
        {
            "hours": [1.0, 2.0, 3.0, 8.0, 9.0, 10.0],
            "score": [30.0, 40.0, 45.0, 80.0, 90.0, 95.0],
            "passed": ["Fail", "Fail", "Fail", "Pass", "Pass", "Pass"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["passed"])
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["hours", "score"],
        target_column="passed",
    )
    pipe.fit(df[["hours", "score"]], lm.transform(df["passed"]))

    ctx = ResolvedModelContext(
        model_version_id="mv-xai-1",
        registered_model_id="rm-1",
        registered_model_name="Pass Classifier",
        version_number=1,
        lifecycle_state="validated",
        resolution_source="version_id",
        artifact_id="art-xai-1",
        artifact_source="training",
        artifact_storage_key="a" * 32 + ".joblib",
        artifact_checksum="b" * 64,
        experiment_id="exp-1",
        dataset_id=None,
        dataset_checksum="c" * 64,
        split_id=None,
        model_id="logistic_regression",
        model_display_name="Logistic Regression",
        problem_type="binary_classification",
        target_column="passed",
        input_features=("hours", "score"),
        decision_threshold=0.65,
        threshold_score_type="probability",
    )
    bundle = {
        "task_family": "classification",
        "pipeline": pipe,
        "label_manager": lm,
        "metadata": {
            "model_id": "logistic_regression",
            "display_name": "Logistic Regression",
            "input_features": ["hours", "score"],
            "output_features": list(pipe.output_features_),
        },
    }
    schema = derive_prediction_input_schema(ctx, bundle)

    out = explain_single_prediction(
        {"hours": 9.0, "score": 88.0},
        ctx=ctx,
        bundle=bundle,
        schema=schema,
        db_manager=db,
        storage=storage,
        settings=settings,
    )
    assert out["model_version_id"] == "mv-xai-1"
    assert out["artifact_id"] == "art-xai-1"
    assert len(out["feature_lineage"]) == 2
    assert len(out["output_space_disclosures"]) == 1
    assert "do NOT directly decompose" in out["output_space_disclosures"][0]
    assert out["explanation"]["predicted_class"] == "Pass"
    db.dispose()
