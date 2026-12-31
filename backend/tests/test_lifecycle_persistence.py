"""Database migration 0009, preservation, downgrade, and concurrent version tests (AML-120)."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.lifecycle import DatasetVersion, ModelVersion, RegisteredModel
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository


def _alembic_cfg(db_url: str) -> Config:
    backend_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def test_migration_0009_upgrade_from_0008_preserves_data_and_downgrades_cleanly(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'mig0009.db'}"
    cfg = _alembic_cfg(db_url)

    # 1. Start at Milestone 11 head (0008) and insert an existing Dataset + Experiment
    command.upgrade(cfg, "0008_create_job_management_tables")
    db = DatabaseManager(database_url=db_url)
    with db.session_scope() as session:
        ds = Dataset(
            id="ds-pre-m12",
            display_name="Legacy DS",
            original_filename="legacy.csv",
            storage_key="legacy001.csv",
            file_format="csv",
            file_size_bytes=128,
            sha256_checksum="a" * 64,
            row_count=10,
            column_count=3,
            status="ready",
        )
        session.add(ds)
        session.flush()
        # Insert experiment using raw SQL matching 0008 columns
        from sqlalchemy import text

        session.execute(
            text(
                "INSERT INTO experiments (id, dataset_id, dataset_checksum, name, description, "
                "target_column, problem_type, status, schema_version, version, config_json, "
                "created_at, updated_at) VALUES (:id, :ds, :ck, :nm, '', 'y', "
                "'binary_classification', 'draft', '1.0', 1, '{}', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            {"id": "exp-pre-m12", "ds": "ds-pre-m12", "ck": "a" * 64, "nm": "Legacy Exp"},
        )

    # 2. Upgrade to 0009 (head)
    upgrade_to_head(database_url=db_url)
    db2 = DatabaseManager(database_url=db_url)
    insp = inspect(db2.engine)
    tables = set(insp.get_table_names())
    for expected in (
        "dataset_versions",
        "configuration_versions",
        "registered_models",
        "model_versions",
        "model_lifecycle_events",
        "environment_snapshots",
        "reproduction_runs",
        "entity_tags",
        "entity_notes",
        "experiment_activity_events",
    ):
        assert expected in tables

    # Existing experiment preserved with safe default M12 columns
    with db2.session_scope() as session:
        exp = session.get(Experiment, "exp-pre-m12")
        assert exp is not None
        assert exp.is_archived is False
        assert exp.is_pinned is False
        assert exp.notes == ""
        assert exp.dataset_version_id is None

        repo = SQLAlchemyLifecycleRepository(session)
        v1_num = repo.next_dataset_version_number("ds-pre-m12")
        assert v1_num == 1
        repo.create_dataset_version(
            DatasetVersion(
                dataset_id="ds-pre-m12",
                version_number=v1_num,
                original_filename="legacy.csv",
                display_name="Legacy v1",
                file_format="csv",
                file_size_bytes=128,
                storage_key="legacy001.csv",
                sha256_checksum="a" * 64,
            )
        )
        assert repo.next_dataset_version_number("ds-pre-m12") == 2

        reg = repo.create_registered_model(
            RegisteredModel(
                name="Fraud Classifier",
                problem_type="binary_classification",
                target_column="y",
            )
        )
        mv1 = repo.create_model_version(
            ModelVersion(
                registered_model_id=reg.id,
                version_number=repo.next_model_version_number(reg.id),
                artifact_id="art-1",
                artifact_source="training",
                artifact_checksum="b" * 64,
                model_id="logistic_regression",
                model_display_name="Logistic Regression",
                problem_type="binary_classification",
                target_column="y",
            )
        )
        assert mv1.version_number == 1
        assert repo.next_model_version_number(reg.id) == 2

    db.dispose()
    db2.dispose()

    # 3. Downgrade cleanly back to 0008 and re-upgrade to 0009
    command.downgrade(cfg, "0008_create_job_management_tables")
    command.upgrade(cfg, "head")
