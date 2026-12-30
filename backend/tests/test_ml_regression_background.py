"""Tests for Milestone 7 Step 16: regression subprocess background execution & mixed usage."""

import json
from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES, TrainingRunStatus
from app.ml_engine.training.configuration import CandidateModelConfig, TrainingRunConfig
from app.repositories.training_repository import (
    SQLAlchemyTrainingRepository,
    TrainingCandidateCreateParams,
    TrainingRunCreateParams,
)
from app.services.training_executor import TrainingJobManager


def _wait_for_run(db: DatabaseManager, run_id: str, timeout: float = 25.0) -> str:
    deadline = time.monotonic() + timeout
    status = "pending"
    while time.monotonic() < deadline:
        with db.session_scope() as session:
            rec = SQLAlchemyTrainingRepository(session).get_run(run_id)
            assert rec is not None
            status = rec.status
            if status in TERMINAL_RUN_STATUSES:
                return status
        time.sleep(0.15)
    return status


def test_background_worker_runs_regression_then_classification_and_recovers_stale(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'bg_mixed.db'}"
    storage_dir = tmp_path / "storage"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)
    app = create_app(settings)

    reg_rows = ["x1,x2,price"] + [
        f"{i * 0.2:.2f},{(i % 5) * 0.5:.2f},{10.0 + 3.0 * (i * 0.2) - (i % 5) * 0.4:.3f}"
        for i in range(60)
    ]
    cls_rows = ["x1,x2,y"] + [f"{i * 0.1:.2f},{(i % 7) * 0.5:.2f},{i % 2}" for i in range(60)]

    with TestClient(app) as client:
        ds_reg = client.post(
            "/api/datasets/upload",
            files={"file": ("reg_bg.csv", ("\n".join(reg_rows) + "\n").encode(), "text/csv")},
        ).json()
        exp_reg = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_reg["id"],
                "config": {
                    "name": "BG Reg Exp",
                    "target_column": "price",
                    "problem_type": "regression",
                    "selected_features": ["x1", "x2"],
                    "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                    "metrics": {
                        "primary_metric": "rmse",
                        "additional_metrics": ["mae", "r2"],
                        "averaging": None,
                    },
                },
            },
        ).json()
        split_reg = client.post(f"/api/experiments/{exp_reg['id']}/split").json()
        snap_reg = client.post(f"/api/experiments/{exp_reg['id']}/snapshot").json()

        ds_cls = client.post(
            "/api/datasets/upload",
            files={"file": ("cls_bg.csv", ("\n".join(cls_rows) + "\n").encode(), "text/csv")},
        ).json()
        exp_cls = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_cls["id"],
                "config": {
                    "name": "BG Cls Exp",
                    "target_column": "y",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1", "x2"],
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                    },
                    "metrics": {"primary_metric": "accuracy"},
                },
            },
        ).json()
        split_cls = client.post(f"/api/experiments/{exp_cls['id']}/split").json()
        snap_cls = client.post(f"/api/experiments/{exp_cls['id']}/snapshot").json()

    db = DatabaseManager(db_url)
    executor = TrainingJobManager(db_manager=db, settings=settings, max_concurrent_runs=1)

    # 1. Execute regression background run
    reg_cfg = TrainingRunConfig(
        name="BG Reg Run",
        profile="custom",
        include_baseline=True,
        baseline_strategy="mean",
        candidates=[
            CandidateModelConfig(model_id="dummy_regressor", hyperparameters={"strategy": "mean"}),
            CandidateModelConfig(model_id="ridge_regressor"),
        ],
    )
    with db.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        r_reg = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp_reg["id"],
                snapshot_id=snap_reg["id"],
                dataset_id=ds_reg["id"],
                dataset_checksum=ds_reg["sha256_checksum"],
                split_id=split_reg["split_id"],
                name=reg_cfg.name,
                problem_type="regression",
                profile="custom",
                primary_metric="rmse",
                total_candidates=2,
                total_folds=3,
                run_config_json=reg_cfg.model_dump_json(),
                snapshot_json=json.dumps(snap_reg["snapshot"]),
            )
        )
        repo.create_candidate(
            TrainingCandidateCreateParams(
                training_run_id=r_reg.id,
                execution_order=0,
                model_id="dummy_regressor",
                display_name="Dummy Regressor (Baseline)",
                label="Baseline (mean)",
                is_baseline=True,
                primary_metric_name="rmse",
                hyperparameters_json='{"strategy": "mean"}',
            )
        )
        repo.create_candidate(
            TrainingCandidateCreateParams(
                training_run_id=r_reg.id,
                execution_order=1,
                model_id="ridge_regressor",
                display_name="Ridge Regression",
                label="Ridge Regression",
                is_baseline=False,
                primary_metric_name="rmse",
                hyperparameters_json="{}",
            )
        )
        reg_run_id = r_reg.id

    assert executor.submit_run(reg_run_id) > 0
    assert _wait_for_run(db, reg_run_id) == TrainingRunStatus.COMPLETED.value

    with db.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        reg_cands = repo.list_candidates(reg_run_id)
        by_id = {c.model_id: c for c in reg_cands}
        assert by_id["ridge_regressor"].rank == 1
        assert by_id["dummy_regressor"].rank == 2
        ridge_metrics = json.loads(by_id["ridge_regressor"].metrics_json)
        assert ridge_metrics["diagnostics"]["available"] is True
        assert ridge_metrics["target_metadata"]["target_column"] == "price"

    # 2. Immediately follow with a classification run on the same job manager
    cls_cfg = TrainingRunConfig(
        name="BG Cls Run",
        profile="custom",
        include_baseline=False,
        candidates=[CandidateModelConfig(model_id="logistic_regression")],
    )
    with db.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        r_cls = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp_cls["id"],
                snapshot_id=snap_cls["id"],
                dataset_id=ds_cls["id"],
                dataset_checksum=ds_cls["sha256_checksum"],
                split_id=split_cls["split_id"],
                name=cls_cfg.name,
                problem_type="binary_classification",
                profile="custom",
                primary_metric="accuracy",
                total_candidates=1,
                total_folds=3,
                run_config_json=cls_cfg.model_dump_json(),
                snapshot_json=json.dumps(snap_cls["snapshot"]),
            )
        )
        repo.create_candidate(
            TrainingCandidateCreateParams(
                training_run_id=r_cls.id,
                execution_order=0,
                model_id="logistic_regression",
                display_name="Logistic Regression",
                label="Logistic Regression",
                is_baseline=False,
                primary_metric_name="accuracy",
                hyperparameters_json="{}",
            )
        )
        cls_run_id = r_cls.id

    assert executor.submit_run(cls_run_id) > 0
    assert _wait_for_run(db, cls_run_id) == TrainingRunStatus.COMPLETED.value

    # 3. Stale interrupted regression run recovery
    with db.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        stale = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp_reg["id"],
                snapshot_id=snap_reg["id"],
                dataset_id=ds_reg["id"],
                dataset_checksum=ds_reg["sha256_checksum"],
                split_id=split_reg["split_id"],
                name="Stale Reg Run",
                problem_type="regression",
                profile="fast",
                primary_metric="rmse",
                total_candidates=1,
                total_folds=3,
                run_config_json=reg_cfg.model_dump_json(),
                snapshot_json=json.dumps(snap_reg["snapshot"]),
            )
        )
        repo.update_run_fields(stale, status=TrainingRunStatus.RUNNING.value, worker_pid=999998)
        stale_id = stale.id

    assert executor.recover_interrupted_runs() == 1
    with db.session_scope() as session:
        rec = SQLAlchemyTrainingRepository(session).get_run(stale_id)
        assert rec is not None and rec.status == TrainingRunStatus.INTERRUPTED.value

    executor.shutdown()
    db.dispose()
