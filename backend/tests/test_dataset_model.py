"""Tests for Dataset ORM metadata model, constraints, UTC timestamps, and Alembic migration."""

from datetime import UTC
from uuid import UUID

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from app.core.database import DatabaseManager
from app.core.migrations import downgrade_to_base, upgrade_to_head
from app.models.dataset import Dataset, DatasetFormat, DatasetStatus


def _sample_dataset(**overrides) -> Dataset:
    defaults = {
        "display_name": "Sales 2026",
        "original_filename": "sales_2026.csv",
        "storage_key": "a" * 32 + ".csv",
        "file_format": DatasetFormat.CSV.value,
        "file_size_bytes": 1024,
        "sha256_checksum": "0" * 64,
        "row_count": None,
        "column_count": None,
        "status": DatasetStatus.UPLOADING.value,
    }
    defaults.update(overrides)
    return Dataset(**defaults)


def test_alembic_migration_creates_and_reverts_datasets_table(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'migrate.db'}"

    upgrade_to_head(database_url=db_url)
    manager = DatabaseManager(db_url)
    try:
        inspector = inspect(manager.engine)
        assert "datasets" in inspector.get_table_names()
        column_names = {col["name"] for col in inspector.get_columns("datasets")}
        assert column_names == {
            "id",
            "display_name",
            "original_filename",
            "storage_key",
            "file_format",
            "file_size_bytes",
            "sha256_checksum",
            "row_count",
            "column_count",
            "status",
            "created_at",
            "updated_at",
        }
        index_names = {idx["name"] for idx in inspector.get_indexes("datasets")}
        assert "ix_datasets_created_at_id" in index_names
        assert "ix_datasets_status" in index_names
    finally:
        manager.dispose()

    downgrade_to_base(database_url=db_url)
    manager = DatabaseManager(db_url)
    try:
        inspector = inspect(manager.engine)
        assert "datasets" not in inspector.get_table_names()
    finally:
        manager.dispose()

    upgrade_to_head(database_url=db_url)


def test_dataset_model_generates_uuid_and_utc_timestamps(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'model.db'}"
    upgrade_to_head(database_url=db_url)
    manager = DatabaseManager(db_url)

    try:
        with manager.session_scope() as session:
            record = _sample_dataset()
            session.add(record)
            session.flush()
            record_id = record.id

        with manager.session_scope() as session:
            loaded = session.get(Dataset, record_id)
            assert loaded is not None
            # Confirm ID is a valid UUID independent of original filename.
            assert str(UUID(loaded.id)) == loaded.id
            assert loaded.original_filename == "sales_2026.csv"
            assert loaded.storage_key != loaded.original_filename
            assert loaded.row_count is None
            assert loaded.column_count is None
            assert loaded.created_at.tzinfo == UTC
            assert loaded.updated_at.tzinfo == UTC
    finally:
        manager.dispose()


def test_dataset_model_enforces_unique_storage_key_and_check_constraints(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'constraints.db'}"
    upgrade_to_head(database_url=db_url)
    manager = DatabaseManager(db_url)

    try:
        session = manager.create_session()
        try:
            session.add(_sample_dataset(storage_key="b" * 32 + ".csv"))
            session.commit()

            session.add(_sample_dataset(storage_key="b" * 32 + ".csv"))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.add(_sample_dataset(storage_key="c" * 32 + ".csv", file_format="parquet"))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.add(_sample_dataset(storage_key="d" * 32 + ".csv", file_size_bytes=0))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.add(_sample_dataset(storage_key="e" * 32 + ".csv", status="invalid"))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.add(_sample_dataset(storage_key="f" * 32 + ".csv", row_count=-1))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()
        finally:
            session.close()
    finally:
        manager.dispose()
