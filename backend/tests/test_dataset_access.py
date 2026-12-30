"""Tests for shared dataset access service, error mapping, and router boundaries."""

import io
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.main import create_app
from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.dataset_loader import get_dataset_preview
from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import DatasetCreateParams, SQLAlchemyDatasetRepository
from app.services import (
    DatasetAccessService,
    DatasetNotFoundError,
    DatasetNotReadyError,
    DatasetStorageMissingError,
    InvalidDatasetIdError,
    validate_dataset_id,
)


@pytest.fixture()
def integration_env(tmp_path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'integration.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)
    db_manager = DatabaseManager.from_settings(settings)
    storage = LocalStorageService.from_settings(settings)
    yield settings, db_manager, storage
    db_manager.dispose()


def test_validate_dataset_id_accepts_uuid_and_rejects_invalid():
    raw_id = str(uuid4())
    assert validate_dataset_id(raw_id) == raw_id

    with pytest.raises(InvalidDatasetIdError) as exc_info:
        validate_dataset_id("not-a-valid-uuid")
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "INVALID_DATASET_ID"


def test_dataset_access_service_loads_ready_dataset_end_to_end(integration_env):
    settings, db_manager, storage = integration_env
    stored = storage.save_stream(
        "datasets",
        io.BytesIO(b"age,city\n25,Paris\n30,Berlin\n"),
        extension=".csv",
    )

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        record = repo.create(
            DatasetCreateParams(
                display_name="People",
                original_filename="people.csv",
                storage_key=stored.storage_key,
                file_format=DatasetFormat.CSV,
                file_size_bytes=stored.size_bytes,
                sha256_checksum=stored.sha256_checksum,
                row_count=2,
                column_count=2,
                status=DatasetStatus.READY,
            )
        )
        dataset_id = record.id

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        access = DatasetAccessService(repository=repo, storage=storage, settings=settings)

        loaded_record, df = access.load_ready_dataframe(dataset_id)
        preview = get_dataset_preview(df, num_rows=10)
        analysis = analyze_dataset(df)

        assert loaded_record.display_name == "People"
        assert preview["total_rows"] == 2
        assert analysis["numerical_columns"] == ["age"]
        assert analysis["categorical_columns"] == ["city"]


def test_dataset_access_service_errors_for_missing_not_ready_and_missing_file(integration_env):
    settings, db_manager, storage = integration_env

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        uploading = repo.create(
            DatasetCreateParams(
                display_name="Uploading",
                original_filename="up.csv",
                storage_key="a" * 32 + ".csv",
                file_format=DatasetFormat.CSV,
                file_size_bytes=100,
                sha256_checksum="0" * 64,
                status=DatasetStatus.UPLOADING,
            )
        )
        orphaned = repo.create(
            DatasetCreateParams(
                display_name="Missing File",
                original_filename="gone.csv",
                storage_key="b" * 32 + ".csv",
                file_format=DatasetFormat.CSV,
                file_size_bytes=100,
                sha256_checksum="1" * 64,
                status=DatasetStatus.READY,
            )
        )
        uploading_id = uploading.id
        orphaned_id = orphaned.id

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        access = DatasetAccessService(repository=repo, storage=storage, settings=settings)

        with pytest.raises(DatasetNotFoundError):
            access.get_dataset_or_raise(str(uuid4()))

        with pytest.raises(DatasetNotReadyError):
            access.get_ready_dataset_path(uploading_id)

        with pytest.raises(DatasetStorageMissingError) as exc_info:
            access.get_ready_dataset_path(orphaned_id)
        assert str(settings.storage_dir) not in exc_info.value.message


def test_service_error_handler_maps_domain_errors_and_no_fake_dataset_endpoints_exist(tmp_path):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
    )
    test_app = create_app(settings)

    # Confirm implemented management routes exist while AML-022 inspection routes are not stubbed.
    paths = set(test_app.openapi()["paths"].keys())
    assert "/api/health" in paths
    assert "/api/datasets/upload" in paths
    assert "/api/datasets/{dataset_id}/preview" not in paths

    @test_app.get("/_test_not_found")
    def trigger_not_found():
        raise DatasetNotFoundError()

    with TestClient(test_app) as client:
        response = client.get("/_test_not_found")
        assert response.status_code == 404
        assert response.json() == {
            "detail": "Dataset not found.",
            "code": "DATASET_NOT_FOUND",
        }
