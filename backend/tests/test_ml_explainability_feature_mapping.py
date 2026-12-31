"""Step 5: Unit tests for feature lineage and additive explanation aggregation."""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.feature_mapping import (
    aggregate_additive_contributions,
    build_feature_lineage,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.services.training_artifact_store import TrainingArtifactStore


def test_feature_lineage_maps_ohe_and_preserves_multi_source_engineered_features(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "age": [22.0, 35.0, 45.0, 28.0, 52.0, 31.0],
            "spend": [10.0, 20.0, 30.0, 15.0, 40.0, 25.0],
            "region": ["north", "south", "north", "east", "south", "east"],
            "churn": ["no", "yes", "yes", "no", "yes", "no"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["churn"])
    prep = PreprocessingConfig(
        name="prep_fe",
        target_column="churn",
        steps=[
            PreprocessingStepConfig(
                id="fe1",
                category="feature_engineering",
                operation="numeric_interactions",
                columns=["age", "spend"],
                params={"pairs": [{"left": "age", "right": "spend"}]},
            ),
            PreprocessingStepConfig(
                id="ohe1",
                category="encoding",
                operation="one_hot_encode",
                columns=["region"],
                params={"handle_unknown": "ignore"},
            ),
        ],
    )
    spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=spec,
        selected_features=["age", "spend", "region"],
        target_column="churn",
        preprocessing_config=prep,
    )
    pipe.fit(df[["age", "spend", "region"]], lm.transform(df["churn"]))

    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        RefitResult(
            model_id="logistic_regression",
            display_name=spec.display_name,
            label=spec.display_name,
            fitted_pipeline=pipe,
            label_manager=lm,
            label_mapping=lm.to_dict(),
            input_features=pipe.input_features_,
            output_features=pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=6,
            held_out_test_row_count=0,
            resampling_summary=None,
            fit_duration_seconds=0.01,
        ),
        training_run_id="r1",
        candidate_id="c1",
        experiment_id="e1",
        dataset_id="d1",
        dataset_checksum="chk",
        split_id="s1",
    )
    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
    )
    ctx = build_artifact_context(bundle)
    lineage = build_feature_lineage(ctx)

    by_out = lineage.by_output_feature()
    ohe_entries = [e for e in lineage.entries if e.source_columns == ("region",)]
    assert len(ohe_entries) == 3

    multi_entries = [e for e in lineage.entries if e.is_multi_source]
    assert len(multi_entries) >= 1
    assert all(not e.aggregatable_to_original for e in multi_entries)

    # Additive aggregation combines OHE components for 'region' while keeping interaction separate
    fake_vals = {name: 0.1 for name in by_out}
    agg, method = aggregate_additive_contributions(lineage, fake_vals, absolute=True)
    assert "sum_of_abs_additive_components" in method
    region_item = next(item for item in agg if item["feature"] == "region")
    assert abs(region_item["value"] - 0.3) < 1e-9
    assert any(item["is_multi_source"] for item in agg)
