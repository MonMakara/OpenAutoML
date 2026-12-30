"""Step 14 tests: Training run persistence, Alembic migration 0004, and interrupted-run recovery."""

from pathlib import Path

from alembic import command

from app.core.database import DatabaseManager
from app.core.migrations import get_alembic_config, upgrade_to_head
from app.ml_engine.training.common import CandidateStatus, TrainingRunStatus
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.repositories.training_repository import (
    SQLAlchemyTrainingRepository,
    TrainingArtifactCreateParams,
    TrainingCandidateCreateParams,
    TrainingRunCreateParams,
)


def test_alembic_migration_0004_upgrade_downgrade_and_repository_crud(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'training_persist.db'}"
    upgrade_to_head(database_url=db_url)

    # Verify clean downgrade to 0003 and upgrade back to head.
    cfg = get_alembic_config(database_url=db_url)
    command.downgrade(cfg, "0003_create_experiments_and_splits_tables")
    command.upgrade(cfg, "head")

    db = DatabaseManager(db_url)
    with db.session_scope() as session:
        ds = Dataset(
            display_name="iris.csv",
            original_filename="iris.csv",
            storage_key="a" * 32 + ".csv",
            file_format="csv",
            file_size_bytes=512,
            sha256_checksum="b" * 64,
            row_count=60,
            column_count=4,
            status="ready",
        )
        session.add(ds)
        session.flush()

        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds.sha256_checksum,
            name="Iris Exp",
            target_column="species",
            problem_type="multiclass_classification",
            status="ready_for_training",
            config_json="{}",
        )
        session.add(exp)
        session.flush()

        repo = SQLAlchemyTrainingRepository(session)
        run = repo.create_run(
            TrainingRunCreateParams(
                experiment_id=exp.id,
                snapshot_id=None,
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                split_id="spl_001",
                name="Run 1",
                problem_type="multiclass_classification",
                profile="fast",
                primary_metric="f1",
                total_candidates=2,
                total_folds=3,
                run_config_json="{}",
                snapshot_json="{}",
            )
        )
        cand = repo.create_candidate(
            TrainingCandidateCreateParams(
                training_run_id=run.id,
                execution_order=0,
                model_id="logistic_regression",
                display_name="Logistic Regression",
                label="Logistic Regression",
                is_baseline=False,
                primary_metric_name="f1",
                hyperparameters_json="{}",
            )
        )
        art = repo.create_artifact(
            TrainingArtifactCreateParams(
                training_run_id=run.id,
                candidate_id=cand.id,
                experiment_id=exp.id,
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                split_id="spl_001",
                model_id="logistic_regression",
                storage_key="c" * 32 + ".joblib",
                sha256_checksum="d" * 64,
                size_bytes=4096,
                refit_partitions_json='["train"]',
                refit_row_count=48,
                held_out_test_row_count=12,
                metadata_json="{}",
            )
        )
        run_id = run.id
        cand_id = cand.id
        art_id = art.id

    with db.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        runs, total = repo.list_runs()
        assert total == 1 and runs[0].id == run_id
        assert repo.count_active_runs() == 1
        assert repo.get_candidate(run_id, cand_id) is not None
        assert repo.get_artifact(art_id) is not None

        # Mark interrupted cleanly (startup recovery behavior)
        repo.mark_run_interrupted(runs[0], "Server restarted during execution.")
        assert runs[0].status == TrainingRunStatus.INTERRUPTED.value
        assert repo.count_active_runs() == 0
        cands = repo.list_candidates(run_id)
        assert cands[0].status == CandidateStatus.CANCELLED.value
    db.dispose()
