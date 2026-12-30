"""Unit tests for DatasetManagementService secure upload and failure cleanup."""

import hashlib
import io
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import pytest

from app.core.config import Settings
from app.core.database import DatabaseError, DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.services.dataset_management_service import DatasetManagementService
from app.services.exceptions import (
    DatasetSizeLimitError,
    DatasetUnsupportedFormatError,
    DatasetValidationError,
    ServiceError,
)


@pytest.fixture()
def upload_env(tmp_path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'upload_service.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(
        storage_dir=storage_dir,
        database_url=db_url,
        max_upload_size_mb=1,
        max_dataset_rows=100,
        max_dataset_columns=20,
    )
    db_manager = DatabaseManager.from_settings(settings)
    storage = LocalStorageService.from_settings(settings)
    storage.ensure_directories()
    yield settings, db_manager, storage
    db_manager.dispose()


def _stored_dataset_files(storage: LocalStorageService) -> list[str]:
    return [
        entry.name
        for entry in (storage.base_dir / "datasets").iterdir()
        if entry.name != ".gitkeep"
    ]


def test_upload_valid_csv_extracts_metadata_checksum_and_sanitizes_name(upload_env):
    settings, db_manager, storage = upload_env
    payload = b"age,city,target\n25,Paris,1\n32,Berlin,0\n"
    expected_sha256 = hashlib.sha256(payload).hexdigest()

    session = db_manager.create_session()
    try:
        repo = SQLAlchemyDatasetRepository(session)
        service = DatasetManagementService(
            session=session, repository=repo, storage=storage, settings=settings
        )
        record = service.upload_dataset(
            file_stream=io.BytesIO(payload),
            original_filename="../../evil/customer data.csv",
            display_name="Customer Churn",
        )

        assert record.display_name == "Customer Churn"
        assert record.original_filename == "customer_data.csv"
        assert record.storage_key != record.original_filename
        assert record.storage_key.endswith(".csv")
        assert record.file_format == DatasetFormat.CSV.value
        assert record.file_size_bytes == len(payload)
        assert record.sha256_checksum == expected_sha256
        assert record.row_count == 2
        assert record.column_count == 3
        assert record.status == DatasetStatus.READY.value
        assert storage.exists("datasets", record.storage_key) is True
    finally:
        session.close()


def test_upload_valid_xlsx_succeeds_with_default_display_name(upload_env):
    settings, db_manager, storage = upload_env
    buffer = io.BytesIO()
    pd.DataFrame({"price": [10.0, 20.5], "tier": ["A", "B"]}).to_excel(
        buffer, index=False, engine="openpyxl"
    )
    buffer.seek(0)

    session = db_manager.create_session()
    try:
        repo = SQLAlchemyDatasetRepository(session)
        service = DatasetManagementService(
            session=session, repository=repo, storage=storage, settings=settings
        )
        record = service.upload_dataset(
            file_stream=buffer,
            original_filename="quarterly_prices.xlsx",
        )

        assert record.display_name == "quarterly_prices"
        assert record.file_format == DatasetFormat.XLSX.value
        assert record.row_count == 2
        assert record.column_count == 2
        assert record.status == DatasetStatus.READY.value
    finally:
        session.close()


def test_upload_rejects_unsupported_empty_malformed_and_zipslip_without_orphans(upload_env):
    settings, db_manager, storage = upload_env
    session = db_manager.create_session()
    try:
        repo = SQLAlchemyDatasetRepository(session)
        service = DatasetManagementService(
            session=session, repository=repo, storage=storage, settings=settings
        )

        with pytest.raises(DatasetUnsupportedFormatError):
            service.upload_dataset(file_stream=io.BytesIO(b"a,b\n1,2\n"), original_filename="x.txt")

        with pytest.raises(DatasetValidationError, match="empty"):
            service.upload_dataset(file_stream=io.BytesIO(b""), original_filename="empty.csv")

        with pytest.raises(DatasetValidationError):
            service.upload_dataset(
                file_stream=io.BytesIO(b"col1,col2\n"),
                original_filename="header_only.csv",
            )

        with pytest.raises(DatasetValidationError, match="binary data"):
            service.upload_dataset(
                file_stream=io.BytesIO(b"a,b\n\x00\x01,2\n"),
                original_filename="binary.csv",
            )

        zip_buf = io.BytesIO()
        with ZipFile(zip_buf, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("../escape.xml", "<bad/>")
        zip_buf.seek(0)
        with pytest.raises(DatasetValidationError, match="unsafe entry path"):
            service.upload_dataset(file_stream=zip_buf, original_filename="evil.xlsx")

        with pytest.raises(DatasetValidationError, match="path separators"):
            service.upload_dataset(
                file_stream=io.BytesIO(b"a,b\n1,2\n"),
                original_filename="good.csv",
                display_name="../sneaky",
            )

        assert _stored_dataset_files(storage) == []
        assert repo.list_datasets().total == 0
    finally:
        session.close()


def test_upload_enforces_streaming_size_limit_and_cleans_up(tmp_path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'limit.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)
    db_manager = DatabaseManager.from_settings(settings)
    storage = LocalStorageService(base_dir=storage_dir, max_file_size_bytes=32)
    storage.ensure_directories()

    session = db_manager.create_session()
    try:
        repo = SQLAlchemyDatasetRepository(session)
        service = DatasetManagementService(
            session=session,
            repository=repo,
            storage=storage,
            settings=Settings(storage_dir=storage_dir, database_url=db_url),
        )
        # Override service settings max bytes via LocalStorageService quota check:
        storage_small = LocalStorageService(
            base_dir=storage_dir, max_file_size_bytes=32, max_total_storage_bytes=32
        )
        service = DatasetManagementService(
            session=session, repository=repo, storage=storage_small, settings=settings
        )

        with pytest.raises(DatasetSizeLimitError):
            service.upload_dataset(
                file_stream=io.BytesIO(b"a,b\n" + b"1,2\n" * 20),
                original_filename="too_large.csv",
            )

        assert _stored_dataset_files(storage_small) == []
        assert repo.list_datasets().total == 0
    finally:
        session.close()
        db_manager.dispose()


def test_upload_rolls_back_and_deletes_stored_file_on_database_failure(upload_env, monkeypatch):
    settings, db_manager, storage = upload_env
    session = db_manager.create_session()
    try:
        repo = SQLAlchemyDatasetRepository(session)

        def fail_create(_params):
            raise DatabaseError("simulated DB failure")

        monkeypatch.setattr(repo, "create", fail_create)
        service = DatasetManagementService(
            session=session, repository=repo, storage=storage, settings=settings
        )

        with pytest.raises(ServiceError) as exc_info:
            service.upload_dataset(
                file_stream=io.BytesIO(b"x,y\n1,2\n"),
                original_filename="valid.csv",
            )

        assert exc_info.value.status_code == 500
        assert exc_info.value.code == "DATABASE_ERROR"
        assert _stored_dataset_files(storage) == []
    finally:
        session.close()
