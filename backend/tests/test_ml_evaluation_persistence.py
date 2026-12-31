"""Step 20 tests: Alembic migration 0006, immutability, idempotency & test-usage tracking."""

from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig
import pytest

from app.core.database import DatabaseError, DatabaseManager
from app.core.migrations import upgrade_to_head
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.repositories.evaluation_repository import (
    ModelEvaluationCreateParams,
    SQLAlchemyEvaluationRepository,
)


def test_alembic_0006_upgrade_downgrade_and_evaluation_repository(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'eval_persist.db'}"
    upgrade_to_head(database_url=db_url)

    # Verify downgrade 0006 -> 0005 -> upgrade back to 0006
    alembic_ini = Path(__file__).resolve().parent.parent / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.downgrade(cfg, "0005_create_optimization_tables")
    command.upgrade(cfg, "head")

    db = DatabaseManager(db_url)
    try:
        with db.session_scope() as session:
            ds = Dataset(
                display_name="Eval DS",
                original_filename="eval.csv",
                storage_key="eval.csv",
                file_format="csv",
                file_size_bytes=100,
                sha256_checksum="a" * 64,
                row_count=50,
                column_count=3,
                status="ready",
            )
            session.add(ds)
            session.flush()
            exp = Experiment(
                dataset_id=ds.id,
                dataset_checksum="a" * 64,
                name="Eval Exp",
                target_column="y",
                problem_type="binary_classification",
                status="ready_for_training",
                config_json="{}",
            )
            session.add(exp)
            session.flush()

            repo = SQLAlchemyEvaluationRepository(session)
            rec = repo.create(
                ModelEvaluationCreateParams(
                    experiment_id=exp.id,
                    snapshot_id=None,
                    dataset_id=ds.id,
                    dataset_checksum="a" * 64,
                    split_id="split-1",
                    training_run_id=None,
                    optimization_run_id=None,
                    candidate_or_trial_id="c-1",
                    artifact_id="art-1",
                    artifact_source="training",
                    model_id="logistic_regression",
                    display_name="Logistic Regression",
                    name="Final Held-Out Test",
                    problem_type="binary_classification",
                    evaluation_source="held_out_test",
                    primary_metric="f1",
                    idempotency_fingerprint="fp" * 32,
                    evaluation_config_json="{}",
                )
            )
            repo.update_fields(
                rec,
                status="completed",
                primary_metric_value=0.88,
                is_immutable=True,
            )

            # Completed immutable record cannot be overwritten
            with pytest.raises(DatabaseError, match="immutable"):
                repo.update_fields(rec, primary_metric_value=0.99)

            # Idempotency lookup finds existing completed record
            found = repo.find_completed_by_fingerprint("fp" * 32)
            assert found is not None and found.id == rec.id

            # Prior held-out evaluation tracking finds record for (dataset_id, split_id)
            prior = repo.list_held_out_for_split(dataset_id=ds.id, split_id="split-1")
            assert len(prior) == 1 and prior[0].id == rec.id

            items, total = repo.list_evaluations(
                dataset_id=ds.id, evaluation_source="held_out_test"
            )
            assert total == 1 and len(items) == 1
    finally:
        db.dispose()
