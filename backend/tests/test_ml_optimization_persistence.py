"""Step 15 tests: Alembic migration 0005 upgrade/downgrade & optimization repository CRUD."""

from pathlib import Path

from alembic import command

from app.core.database import DatabaseManager
from app.core.migrations import get_alembic_config, upgrade_to_head
from app.ml_engine.optimization.common import OptimizationRunStatus, TrialStatus
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.repositories.optimization_repository import (
    OptimizationArtifactCreateParams,
    OptimizationRunCreateParams,
    OptimizationTrialCreateParams,
    SQLAlchemyOptimizationRepository,
)


def test_alembic_migration_0005_and_optimization_repository_crud(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'opt_persist.db'}"
    upgrade_to_head(database_url=db_url)

    # Verify clean downgrade to 0004 and upgrade back to head
    cfg = get_alembic_config(database_url=db_url)
    command.downgrade(cfg, "0004_create_training_tables")
    command.upgrade(cfg, "head")

    db = DatabaseManager(db_url)
    with db.session_scope() as session:
        ds = Dataset(
            display_name="housing.csv",
            original_filename="housing.csv",
            storage_key="f" * 32 + ".csv",
            file_format="csv",
            file_size_bytes=1024,
            sha256_checksum="e" * 64,
            row_count=80,
            column_count=4,
            status="ready",
        )
        session.add(ds)
        session.flush()

        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds.sha256_checksum,
            name="Housing Reg Exp",
            target_column="price",
            problem_type="regression",
            status="ready_for_training",
            config_json="{}",
        )
        session.add(exp)
        session.flush()

        repo = SQLAlchemyOptimizationRepository(session)
        run = repo.create_run(
            OptimizationRunCreateParams(
                experiment_id=exp.id,
                snapshot_id=None,
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                split_id="spl_001",
                name="Ridge Random Search",
                problem_type="regression",
                profile="fast",
                method="random_search",
                primary_metric="rmse",
                direction="minimize",
                max_trials=10,
                total_folds=3,
                run_config_json="{}",
                snapshot_json="{}",
            )
        )
        tr = repo.create_trial(
            OptimizationTrialCreateParams(
                optimization_run_id=run.id,
                trial_number=1,
                model_id="ridge_regressor",
                display_name="Ridge Regression",
                is_baseline=False,
                is_default_reference=False,
                primary_metric_name="rmse",
                hyperparameters_json='{"alpha": 1.0}',
                status=TrialStatus.RUNNING.value,
            )
        )
        art = repo.create_artifact(
            OptimizationArtifactCreateParams(
                optimization_run_id=run.id,
                trial_id=tr.id,
                experiment_id=exp.id,
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                split_id="spl_001",
                model_id="ridge_regressor",
                storage_key="1" * 32 + ".joblib",
                sha256_checksum="2" * 64,
                size_bytes=2048,
                refit_partitions_json='["train"]',
                refit_row_count=64,
                held_out_test_row_count=16,
                metadata_json="{}",
            )
        )
        assert repo.get_artifact(art.id) is not None

        rows, total = repo.list_runs(problem_type="regression", method="random_search")
        assert total == 1 and rows[0].id == run.id

        trials, t_total = repo.list_trials(run.id, model_id="ridge_regressor")
        assert t_total == 1 and trials[0].id == tr.id

        repo.mark_run_interrupted(run, "Simulated process crash.")
        assert run.status == OptimizationRunStatus.INTERRUPTED.value
        assert tr.status == TrialStatus.INTERRUPTED.value

    db.dispose()
