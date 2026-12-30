"""Step 14 tests: Development-only refit of optimized classification & regression trials + SHA-256."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.storage import LocalStorageService
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig
from app.ml_engine.optimization.refit import refit_optimized_trial
from app.ml_engine.training.configuration import TargetTransformConfig
from app.ml_engine.training.exceptions import ArtifactIntegrityError
from app.services.training_artifact_store import TrainingArtifactStore


def test_refit_optimized_trial_preserves_metadata_units_and_sha256_integrity(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(14)
    n = 75
    x1 = rng.uniform(1.0, 5.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    y = np.exp(0.4 * x1 + 0.2 * x2) + 5.0 + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    manifest = {
        "train_indices": list(range(60)),
        "validation_indices": [],
        "test_indices": list(range(60, 75)),
    }
    exp = ExperimentConfig(
        name="Opt Refit Reg",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=["r2"], averaging=None),
    )

    refit = refit_optimized_trial(
        df,
        experiment_config=exp,
        split_manifest=manifest,
        model_id="ridge_regressor",
        hyperparameters={"alpha": 0.25},
        random_state=42,
        target_transform=TargetTransformConfig(method="log1p"),
    )
    assert refit.refit_row_count == 60
    assert refit.held_out_test_row_count == 15
    assert refit.target_transform_method == "log1p"

    storage = LocalStorageService(tmp_path / "storage")
    store = TrainingArtifactStore(storage)
    checksum = "e" * 64
    stored = store.save_refit_artifact(
        refit,
        training_run_id="opt_run_1",
        candidate_id="opt_trial_3",
        experiment_id="exp_1",
        dataset_id="ds_1",
        dataset_checksum=checksum,
        split_id="sp_1",
        extra_metadata={
            "source": "hyperparameter_optimization",
            "optimization_run_id": "opt_run_1",
            "optimization_trial_id": "opt_trial_3",
            "trial_number": 3,
        },
    )
    assert stored.metadata["optimization_run_id"] == "opt_run_1"
    assert stored.metadata["trial_number"] == 3

    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key,
        expected_sha256=stored.sha256_checksum,
        expected_dataset_checksum=checksum,
    )
    probe = pd.DataFrame({"x1": [2.0, 4.0], "x2": [0.0, 1.0]})
    np.testing.assert_allclose(
        refit.fitted_pipeline.predict(probe),
        bundle["pipeline"].predict(probe),
        rtol=1e-12,
        atol=1e-12,
    )

    # Tampered artifact refused before joblib.load()
    storage.resolve_safe_path("models", stored.storage_key).write_bytes(b"corrupted")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        store.load_verified_artifact(
            storage_key=stored.storage_key,
            expected_sha256=stored.sha256_checksum,
        )
