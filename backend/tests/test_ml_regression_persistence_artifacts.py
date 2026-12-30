"""Tests for Milestone 7 Step 15: shared training persistence & regression artifact store."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig
from app.ml_engine.training.comparison import refit_selected_regression_candidate
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    validate_candidate_config,
)
from app.ml_engine.training.exceptions import ArtifactIntegrityError
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.repositories.training_repository import (
    SQLAlchemyTrainingRepository,
    TrainingArtifactCreateParams,
    TrainingCandidateCreateParams,
    TrainingRunCreateParams,
)
from app.services.training_artifact_store import TrainingArtifactStore


def _seed_dataset_and_experiment(
    session,
    *,
    name: str,
    problem_type: str,
    storage_hex: str,
    checksum: str,
) -> tuple[Dataset, Experiment]:
    ds = Dataset(
        display_name=f"{name}.csv",
        original_filename=f"{name}.csv",
        storage_key=storage_hex + ".csv",
        file_format="csv",
        file_size_bytes=512,
        sha256_checksum=checksum,
        row_count=60,
        column_count=3,
        status="ready",
    )
    session.add(ds)
    session.flush()
    exp = Experiment(
        dataset_id=ds.id,
        dataset_checksum=ds.sha256_checksum,
        name=f"{name} Exp",
        target_column="y",
        problem_type=problem_type,
        status="ready_for_training",
        config_json="{}",
    )
    session.add(exp)
    session.flush()
    return ds, exp


def test_training_repository_filters_problem_type_and_status(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'm7_persist.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(db_url)

    with db.session_scope() as session:
        ds1, exp_cls = _seed_dataset_and_experiment(
            session,
            name="cls_data",
            problem_type="binary_classification",
            storage_hex="a" * 32,
            checksum="a" * 64,
        )
        ds2, exp_reg = _seed_dataset_and_experiment(
            session,
            name="reg_data",
            problem_type="regression",
            storage_hex="b" * 32,
            checksum="b" * 64,
        )

        repo = SQLAlchemyTrainingRepository(session)
        r_cls = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp_cls.id,
                snapshot_id=None,
                dataset_id=ds1.id,
                dataset_checksum=ds1.sha256_checksum,
                split_id="sp_1",
                name="Cls Run",
                problem_type="binary_classification",
                profile="fast",
                primary_metric="f1",
                total_candidates=2,
                total_folds=3,
                run_config_json="{}",
                snapshot_json="{}",
            )
        )
        repo.update_run_fields(r_cls, status="completed")

        r_reg = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp_reg.id,
                snapshot_id=None,
                dataset_id=ds2.id,
                dataset_checksum=ds2.sha256_checksum,
                split_id="sp_2",
                name="Reg Run",
                problem_type="regression",
                profile="balanced",
                primary_metric="rmse",
                total_candidates=3,
                total_folds=5,
                run_config_json="{}",
                snapshot_json="{}",
            )
        )
        repo.update_run_fields(r_reg, status="failed")

        reg_rows, reg_total = repo.list_runs(problem_type="regression")
        assert reg_total == 1 and reg_rows[0].id == r_reg.id

        cls_rows, cls_total = repo.list_runs(problem_type="binary_classification")
        assert cls_total == 1 and cls_rows[0].id == r_cls.id

        comp_rows, comp_total = repo.list_runs(status="completed")
        assert comp_total == 1 and comp_rows[0].id == r_cls.id

        all_rows, all_total = repo.list_runs()
        assert all_total == 2 and len(all_rows) == 2

    db.dispose()


def test_regression_refit_artifact_save_reload_predictions_and_tamper_rejection(
    tmp_path: Path,
) -> None:
    storage = LocalStorageService(tmp_path / "storage")
    store = TrainingArtifactStore(storage)
    db_url = f"sqlite:///{tmp_path / 'm7_art.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(db_url)

    rng = np.random.default_rng(77)
    n = 60
    x1 = rng.uniform(1.0, 5.0, n)
    x2 = rng.uniform(0.0, 3.0, n)
    y = np.exp(0.5 * x1 + 0.2 * x2) + 3.0 + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    manifest = {
        "train_indices": list(range(0, 48)),
        "validation_indices": [],
        "test_indices": list(range(48, 60)),
    }
    cfg = ExperimentConfig(
        name="Art Reg",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=["r2"], averaging=None),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor"), problem_type="regression"
    )
    refit = refit_selected_regression_candidate(
        df,
        experiment_config=cfg,
        split_manifest=manifest,
        candidate=cand,
        target_transform=TargetTransformConfig(method="log1p"),
    )

    checksum = "c" * 64
    with db.session_scope() as session:
        ds, exp = _seed_dataset_and_experiment(
            session,
            name="reg_art",
            problem_type="regression",
            storage_hex="c" * 32,
            checksum=checksum,
        )
        repo = SQLAlchemyTrainingRepository(session)
        run = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp.id,
                snapshot_id=None,
                dataset_id=ds.id,
                dataset_checksum=checksum,
                split_id="sp_1",
                name="Art Run",
                problem_type="regression",
                profile="custom",
                primary_metric="rmse",
                total_candidates=1,
                total_folds=3,
                run_config_json="{}",
                snapshot_json="{}",
            )
        )
        c_rec = repo.create_candidate(
            TrainingCandidateCreateParams(
                training_run_id=run.id,
                execution_order=0,
                model_id="ridge_regressor",
                display_name="Ridge",
                label="Ridge",
                is_baseline=False,
                primary_metric_name="rmse",
                hyperparameters_json="{}",
            )
        )
        stored = store.save_refit_artifact(
            refit,
            training_run_id=run.id,
            candidate_id=c_rec.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=checksum,
            split_id="sp_1",
        )
        assert stored.metadata["task_family"] == "regression"
        assert stored.metadata["target_transform_method"] == "log1p"
        assert stored.metadata["target_metadata"]["target_column"] == "y"

        art = repo.create_artifact(
            TrainingArtifactCreateParams(
                training_run_id=run.id,
                candidate_id=c_rec.id,
                experiment_id=exp.id,
                dataset_id=ds.id,
                dataset_checksum=checksum,
                split_id="sp_1",
                model_id="ridge_regressor",
                storage_key=stored.storage_key,
                sha256_checksum=stored.sha256_checksum,
                size_bytes=stored.size_bytes,
                refit_partitions_json='["train"]',
                refit_row_count=48,
                held_out_test_row_count=12,
                metadata_json="{}",
            )
        )
        assert repo.get_artifact(art.id) is not None

    # Reload and verify bit-for-bit identical original-unit predictions
    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key,
        expected_sha256=stored.sha256_checksum,
        expected_dataset_checksum=checksum,
    )
    probe = pd.DataFrame({"x1": [2.0, 4.0], "x2": [1.0, 2.5]})
    expected = refit.fitted_pipeline.predict(probe)
    reloaded = bundle["pipeline"].predict(probe)
    np.testing.assert_allclose(expected, reloaded, rtol=1e-12, atol=1e-12)

    # Tampered artifact must be rejected BEFORE deserialization
    artifact_path = storage.resolve_safe_path("models", stored.storage_key)
    artifact_path.write_bytes(b"tampered-bytes")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        store.load_verified_artifact(
            storage_key=stored.storage_key,
            expected_sha256=stored.sha256_checksum,
        )

    db.dispose()
