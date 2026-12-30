"""Unit tests for DatasetRepository CRUD, pagination, constraints, and transaction ownership."""

from datetime import UTC, datetime, timedelta

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import (
    MAX_PAGE_LIMIT,
    DatasetConflictError,
    DatasetCreateParams,
    DatasetRepository,
    DatasetUpdateParams,
    SQLAlchemyDatasetRepository,
)


@pytest.fixture()
def db_manager(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'repo.db'}"
    upgrade_to_head(database_url=db_url)
    manager = DatabaseManager(db_url)
    yield manager
    manager.dispose()


def _params(seed: str, **overrides) -> DatasetCreateParams:
    defaults = {
        "display_name": f"Dataset {seed}",
        "original_filename": f"dataset_{seed}.csv",
        "storage_key": f"{seed.ljust(32, '0')[:32]}.csv",
        "file_format": DatasetFormat.CSV,
        "file_size_bytes": 512,
        "sha256_checksum": seed.ljust(64, "a")[:64],
        "status": DatasetStatus.READY,
    }
    defaults.update(overrides)
    return DatasetCreateParams(**defaults)


def test_repository_create_get_exists_update_and_delete(db_manager):
    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        assert isinstance(repo, DatasetRepository)

        created = repo.create(_params("1", status=DatasetStatus.UPLOADING))
        dataset_id = created.id
        assert repo.exists(dataset_id) is True

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        fetched = repo.get_by_id(dataset_id)
        assert fetched is not None
        assert fetched.display_name == "Dataset 1"
        assert fetched.status == DatasetStatus.UPLOADING.value

        updated = repo.update(
            dataset_id,
            DatasetUpdateParams(
                display_name="Cleaned Sales",
                row_count=250,
                column_count=8,
                status=DatasetStatus.READY,
            ),
        )
        assert updated is not None
        assert updated.display_name == "Cleaned Sales"
        assert updated.row_count == 250
        assert updated.column_count == 8
        assert updated.status == DatasetStatus.READY.value

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        assert repo.delete(dataset_id) is True
        assert repo.delete(dataset_id) is False
        assert repo.exists(dataset_id) is False
        assert repo.get_by_id(dataset_id) is None
        assert repo.update(dataset_id, DatasetUpdateParams(display_name="Ghost")) is None


def test_repository_bounded_pagination_ordering_and_status_filter(db_manager):
    base_time = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        for idx in range(5):
            rec = repo.create(
                _params(
                    str(idx),
                    status=DatasetStatus.READY if idx < 4 else DatasetStatus.FAILED,
                )
            )
            rec.created_at = base_time + timedelta(minutes=idx)
            session.flush()

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)

        page_one = repo.list_datasets(limit=2, offset=0)
        assert page_one.total == 5
        assert page_one.limit == 2
        assert page_one.offset == 0
        assert [item.display_name for item in page_one.items] == ["Dataset 4", "Dataset 3"]

        page_two = repo.list_datasets(limit=2, offset=2)
        assert [item.display_name for item in page_two.items] == ["Dataset 2", "Dataset 1"]

        ready_only = repo.list_datasets(limit=10, offset=0, status=DatasetStatus.READY)
        assert ready_only.total == 4
        assert len(ready_only.items) == 4

        with pytest.raises(ValueError, match="limit"):
            repo.list_datasets(limit=0)
        with pytest.raises(ValueError, match="limit"):
            repo.list_datasets(limit=MAX_PAGE_LIMIT + 1)
        with pytest.raises(ValueError, match="offset"):
            repo.list_datasets(offset=-1)


def test_repository_duplicate_storage_key_raises_conflict_error(db_manager):
    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        repo.create(_params("dup"))

    session = db_manager.create_session()
    try:
        repo = SQLAlchemyDatasetRepository(session)
        with pytest.raises(DatasetConflictError):
            repo.create(_params("dup"))
        session.rollback()
    finally:
        session.close()


def test_service_transaction_rollback_discards_repository_changes(db_manager):
    created_id = ""
    with pytest.raises(RuntimeError, match="storage write failed"):
        with db_manager.session_scope() as session:
            repo = SQLAlchemyDatasetRepository(session)
            created = repo.create(_params("rollback"))
            created_id = created.id
            raise RuntimeError("storage write failed")

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        assert repo.exists(created_id) is False
