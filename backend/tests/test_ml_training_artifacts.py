"""Step 16 tests: Trusted internal classification artifact persistence & SHA-256 tamper rejection."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.storage import LocalStorageService
from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig
from app.ml_engine.training.comparison import refit_selected_classification_candidate
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config
from app.ml_engine.training.exceptions import ArtifactIntegrityError
from app.services.training_artifact_store import ClassificationArtifactStore


def test_save_verify_reload_and_tamper_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, size=50),
            "cat": ["a", "b"] * 25,
            "y": ["yes" if i % 2 == 0 else "no" for i in range(50)],
        }
    )
    manifest = {
        "train_indices": list(range(0, 40)),
        "validation_indices": [],
        "test_indices": list(range(40, 50)),
    }
    cfg = ExperimentConfig(
        name="Art Exp",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "cat"],
        metrics=MetricsConfig(primary_metric="accuracy"),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression"),
        problem_type="binary_classification",
    )
    refit = refit_selected_classification_candidate(
        df, experiment_config=cfg, split_manifest=manifest, candidate=cand
    )

    storage = LocalStorageService(tmp_path / "storage")
    store = ClassificationArtifactStore(storage)
    stored = store.save_refit_artifact(
        refit,
        training_run_id="run_1",
        candidate_id="cand_1",
        experiment_id="exp_1",
        dataset_id="ds_1",
        dataset_checksum="f" * 64,
        split_id="spl_1",
    )
    assert stored.size_bytes > 0
    assert stored.metadata["input_features"] == ["x1", "cat"]
    assert "scikit_learn" in stored.metadata["dependency_versions"]

    # Verified reload reproduces exact predictions on held-out rows.
    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key,
        expected_sha256=stored.sha256_checksum,
        expected_dataset_checksum="f" * 64,
    )
    X_sample = df.iloc[40:45][["x1", "cat"]]
    assert np.array_equal(
        refit.fitted_pipeline.predict(X_sample),
        bundle["pipeline"].predict(X_sample),
    )

    # Tampering on disk MUST be caught BEFORE joblib.load() runs.
    artifact_file = (tmp_path / "storage" / "models") / stored.storage_key
    artifact_file.write_bytes(b"tampered-corrupted-bytes")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        store.load_verified_artifact(
            storage_key=stored.storage_key,
            expected_sha256=stored.sha256_checksum,
        )

    assert store.delete_artifact(stored.storage_key) is True
    assert not artifact_file.exists()
