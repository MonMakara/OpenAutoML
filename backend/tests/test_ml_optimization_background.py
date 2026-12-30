"""Step 16 tests: Optimization background subprocess execution, recovery & continuation resume."""

import json
from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.optimization.common import (
    TERMINAL_OPTIMIZATION_STATUSES,
    OptimizationMethod,
    OptimizationProfile,
    OptimizationRunStatus,
    TrialStatus,
)
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.repositories.optimization_repository import (
    OptimizationRunCreateParams,
    OptimizationTrialCreateParams,
    SQLAlchemyOptimizationRepository,
)
from app.services.optimization_executor import OptimizationJobManager


def _wait_opt(db: DatabaseManager, run_id: str, timeout: float = 25.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with db.session_scope() as session:
            rec = SQLAlchemyOptimizationRepository(session).get_run(run_id)
            assert rec is not None
            if rec.status in TERMINAL_OPTIMIZATION_STATUSES:
                return rec.status
        time.sleep(0.15)
    return "timeout"


def test_optimization_background_subprocess_recovery_and_resume_continuation(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'bg_opt.db'}"
    storage_dir = tmp_path / "storage"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)
    app = create_app(settings)

    rows = ["x1,x2,price"] + [
        f"{i * 0.25:.2f},{(i % 5) * 0.6:.2f},{15.0 + 3.5 * (i * 0.25) - (i % 5) * 0.5:.3f}"
        for i in range(60)
    ]
    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/upload",
            files={"file": ("opt_bg.csv", ("\n".join(rows) + "\n").encode(), "text/csv")},
        ).json()
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "BG Opt Reg",
                    "target_column": "price",
                    "problem_type": "regression",
                    "selected_features": ["x1", "x2"],
                    "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                    "metrics": {
                        "primary_metric": "rmse",
                        "additional_metrics": ["r2"],
                        "averaging": None,
                    },
                },
            },
        ).json()
        split = client.post(f"/api/experiments/{exp['id']}/split").json()
        snap = client.post(f"/api/experiments/{exp['id']}/snapshot").json()

    db = DatabaseManager(db_url)
    executor = OptimizationJobManager(db_manager=db, settings=settings, max_concurrent_runs=1)

    opt_cfg = OptimizationRunConfig(
        name="BG Random Ridge",
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.RANDOM_SEARCH,
        model_ids=["ridge_regressor"],
        include_baseline=True,
        include_default_reference=True,
        max_trials=4,
        max_trials_per_model=4,
    )
    with db.session_scope() as session:
        repo = SQLAlchemyOptimizationRepository(session)
        run = repo.create_run(
            OptimizationRunCreateParams(
                experiment_id=exp["id"],
                snapshot_id=snap["id"],
                dataset_id=ds["id"],
                dataset_checksum=ds["sha256_checksum"],
                split_id=split["split_id"],
                name=opt_cfg.name,
                problem_type="regression",
                profile="custom",
                method="random_search",
                primary_metric="rmse",
                direction="minimize",
                max_trials=4,
                total_folds=3,
                run_config_json=opt_cfg.model_dump_json(),
                snapshot_json=json.dumps(snap["snapshot"]),
            )
        )
        run_id = run.id

    assert executor.submit_run(run_id) > 0
    assert _wait_opt(db, run_id) == OptimizationRunStatus.COMPLETED.value

    with db.session_scope() as session:
        repo = SQLAlchemyOptimizationRepository(session)
        rec = repo.get_run(run_id)
        assert rec is not None and rec.best_trial_id is not None
        trials, total = repo.list_trials(run_id)
        # 1 baseline + 1 default + 4 random search trials = 6 total trials
        assert total == 6
        assert any(t.rank == 1 for t in trials)

        # Simulate stale interrupted run with 1 completed trial already saved
        stale = repo.create_run(
            OptimizationRunCreateParams(
                experiment_id=exp["id"],
                snapshot_id=snap["id"],
                dataset_id=ds["id"],
                dataset_checksum=ds["sha256_checksum"],
                split_id=split["split_id"],
                name="Stale Interrupted Opt",
                problem_type="regression",
                profile="custom",
                method="random_search",
                primary_metric="rmse",
                direction="minimize",
                max_trials=3,
                total_folds=3,
                run_config_json=opt_cfg.model_copy(update={"max_trials": 3}).model_dump_json(),
                snapshot_json=json.dumps(snap["snapshot"]),
            )
        )
        repo.update_run_fields(stale, status=OptimizationRunStatus.RUNNING.value, worker_pid=999997)
        repo.create_trial(
            OptimizationTrialCreateParams(
                optimization_run_id=stale.id,
                trial_number=1,
                model_id="ridge_regressor",
                display_name="Ridge Regression",
                is_baseline=False,
                is_default_reference=False,
                primary_metric_name="rmse",
                hyperparameters_json='{"alpha": 2.5}',
                status=TrialStatus.COMPLETED.value,
            )
        )
        stale_id = stale.id

    assert executor.recover_interrupted_runs() == 1
    with db.session_scope() as session:
        rec_s = SQLAlchemyOptimizationRepository(session).get_run(stale_id)
        assert rec_s is not None and rec_s.status == OptimizationRunStatus.INTERRUPTED.value
        # Resume continuation: reset cancel/status and submit again; trial #1 is preserved!
        SQLAlchemyOptimizationRepository(session).update_run_fields(
            rec_s, status=OptimizationRunStatus.PENDING.value, resumed_count=1
        )

    assert executor.submit_run(stale_id) > 0
    assert _wait_opt(db, stale_id) == OptimizationRunStatus.COMPLETED.value
    with db.session_scope() as session:
        trials_resumed, total_resumed = SQLAlchemyOptimizationRepository(session).list_trials(
            stale_id
        )
        # Trial #1 preserved + baseline + default + 2 remaining search trials = 5 trials total
        assert total_resumed == 5
        assert trials_resumed[0].trial_number == 1
        assert json.loads(trials_resumed[0].hyperparameters_json) == {"alpha": 2.5}

    executor.shutdown()
    db.dispose()
