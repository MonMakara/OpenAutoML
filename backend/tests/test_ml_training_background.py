"""Step 15 tests: Bounded subprocess background execution, cancellation, and startup recovery."""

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


def test_background_subprocess_executes_training_run_and_recovers_interrupted(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'bg_train.db'}"
    storage_dir = tmp_path / "storage"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)
    app = create_app(settings)

    rows = ["x1,x2,y"] + [f"{i * 0.1:.2f},{(i % 7) * 0.5:.2f},{i % 2}" for i in range(60)]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/upload",
            files={"file": ("bg.csv", csv_bytes, "text/csv")},
        ).json()
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "BG Exp",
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
        split = client.post(f"/api/experiments/{exp['id']}/split").json()
        snap = client.post(f"/api/experiments/{exp['id']}/snapshot").json()

    db = DatabaseManager(db_url)
    run_cfg = TrainingRunConfig(
        name="Subprocess Run",
        profile="custom",
        include_baseline=True,
        candidates=[
            CandidateModelConfig(
                model_id="dummy_classifier", hyperparameters={"strategy": "most_frequent"}
            ),
            CandidateModelConfig(model_id="logistic_regression"),
        ],
    )
    with db.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        run = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp["id"],
                snapshot_id=snap["id"],
                dataset_id=ds["id"],
                dataset_checksum=ds["sha256_checksum"],
                split_id=split["split_id"],
                name=run_cfg.name,
                problem_type="binary_classification",
                profile="custom",
                primary_metric="accuracy",
                total_candidates=2,
                total_folds=3,
                run_config_json=run_cfg.model_dump_json(),
                snapshot_json=json.dumps(snap["snapshot"]),
            )
        )
        repo.create_candidate(
            TrainingCandidateCreateParams(
                training_run_id=run.id,
                execution_order=0,
                model_id="dummy_classifier",
                display_name="Dummy Classifier (Baseline)",
                label="Baseline (most_frequent)",
                is_baseline=True,
                primary_metric_name="accuracy",
                hyperparameters_json='{"strategy": "most_frequent"}',
            )
        )
        repo.create_candidate(
            TrainingCandidateCreateParams(
                training_run_id=run.id,
                execution_order=1,
                model_id="logistic_regression",
                display_name="Logistic Regression",
                label="Logistic Regression",
                is_baseline=False,
                primary_metric_name="accuracy",
                hyperparameters_json="{}",
            )
        )
        run_id = run.id

    executor = TrainingJobManager(db_manager=db, settings=settings, max_concurrent_runs=1)
    pid = executor.submit_run(run_id)
    assert pid > 0

    deadline = time.monotonic() + 25.0
    final_status = None
    while time.monotonic() < deadline:
        with db.session_scope() as session:
            r = SQLAlchemyTrainingRepository(session).get_run(run_id)
            assert r is not None
            final_status = r.status
            if final_status in TERMINAL_RUN_STATUSES:
                break
        time.sleep(0.15)

    assert final_status == TrainingRunStatus.COMPLETED.value

    with db.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        cands = repo.list_candidates(run_id)
        assert len(cands) == 2
        assert all(c.status == "completed" for c in cands)
        assert all(c.rank in (1, 2) for c in cands)

        # Simulate a stale interrupted run (running with dead PID) and verify recovery.
        stale = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp["id"],
                snapshot_id=snap["id"],
                dataset_id=ds["id"],
                dataset_checksum=ds["sha256_checksum"],
                split_id=split["split_id"],
                name="Stale Run",
                problem_type="binary_classification",
                profile="fast",
                primary_metric="accuracy",
                total_candidates=1,
                total_folds=3,
                run_config_json=run_cfg.model_dump_json(),
                snapshot_json=json.dumps(snap["snapshot"]),
            )
        )
        repo.update_run_fields(stale, status=TrainingRunStatus.RUNNING.value, worker_pid=999999)
        stale_id = stale.id

    recovered = executor.recover_interrupted_runs()
    assert recovered == 1
    with db.session_scope() as session:
        stale_after = SQLAlchemyTrainingRepository(session).get_run(stale_id)
        assert stale_after is not None
        assert stale_after.status == TrainingRunStatus.INTERRUPTED.value

    executor.shutdown()
    db.dispose()
