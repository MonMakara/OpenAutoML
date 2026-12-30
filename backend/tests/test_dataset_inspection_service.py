"""Unit tests for DatasetInspectionService stored dataset loading integration."""

import io
from uuid import uuid4

import pandas as pd
import pytest

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import DatasetCreateParams, SQLAlchemyDatasetRepository
from app.services.dataset_access import DatasetAccessService
from app.services.dataset_inspection_service import DatasetInspectionService
from app.services.exceptions import (
    DatasetNotFoundError,
    DatasetNotReadyError,
    DatasetStorageMissingError,
    DatasetValidationError,
    InvalidDatasetIdError,
)


@pytest.fixture()
def inspection_env(tmp_path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'inspection.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(
        storage_dir=storage_dir,
        database_url=db_url,
        max_dataset_rows=50,
        max_dataset_columns=10,
    )
    db_manager = DatabaseManager.from_settings(settings)
    storage = LocalStorageService.from_settings(settings)
    storage.ensure_directories()
    yield settings, db_manager, storage
    db_manager.dispose()


def _seed_dataset(
    db_manager: DatabaseManager,
    storage: LocalStorageService,
    *,
    payload: bytes,
    extension: str = ".csv",
    display_name: str = "Sample",
    status: DatasetStatus = DatasetStatus.READY,
    store_file: bool = True,
) -> str:
    if store_file:
        stored = storage.save_stream("datasets", io.BytesIO(payload), extension=extension)
        storage_key = stored.storage_key
        size_bytes = stored.size_bytes
        checksum = stored.sha256_checksum
    else:
        storage_key = uuid4().hex + extension
        size_bytes = max(len(payload), 1)
        checksum = "0" * 64

    file_format = DatasetFormat.CSV if extension == ".csv" else DatasetFormat.XLSX
    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        record = repo.create(
            DatasetCreateParams(
                display_name=display_name,
                original_filename=f"{display_name.lower()}{extension}",
                storage_key=storage_key,
                file_format=file_format,
                file_size_bytes=size_bytes,
                sha256_checksum=checksum,
                status=status,
            )
        )
        return record.id


def test_load_stored_csv_and_xlsx_datasets(inspection_env):
    settings, db_manager, storage = inspection_env

    csv_id = _seed_dataset(
        db_manager,
        storage,
        payload=b"age,city\n24,Paris\n35,Tokyo\n",
        extension=".csv",
        display_name="Cities",
    )

    xlsx_buf = io.BytesIO()
    pd.DataFrame({"price": [12.5, 19.0], "active": [True, False]}).to_excel(
        xlsx_buf, index=False, engine="openpyxl"
    )
    xlsx_id = _seed_dataset(
        db_manager,
        storage,
        payload=xlsx_buf.getvalue(),
        extension=".xlsx",
        display_name="Prices",
    )

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        service = DatasetInspectionService(
            DatasetAccessService(repository=repo, storage=storage, settings=settings)
        )

        loaded_csv = service.load_stored_dataset(csv_id)
        assert loaded_csv.record.display_name == "Cities"
        assert list(loaded_csv.dataframe.columns) == ["age", "city"]
        assert len(loaded_csv.dataframe) == 2

        loaded_xlsx = service.load_stored_dataset(xlsx_id)
        assert loaded_xlsx.record.display_name == "Prices"
        assert list(loaded_xlsx.dataframe.columns) == ["price", "active"]
        assert len(loaded_xlsx.dataframe) == 2


def test_load_stored_dataset_enforces_limits_and_safe_errors(inspection_env):
    settings, db_manager, storage = inspection_env

    not_ready_id = _seed_dataset(
        db_manager,
        storage,
        payload=b"a,b\n1,2\n",
        status=DatasetStatus.UPLOADING,
    )
    missing_file_id = _seed_dataset(
        db_manager,
        storage,
        payload=b"a,b\n1,2\n",
        store_file=False,
    )
    malformed_xlsx_id = _seed_dataset(
        db_manager,
        storage,
        payload=b"corrupted-not-a-zip-secret-row-value",
        extension=".xlsx",
    )
    too_many_rows_csv = "x\n" + "\n".join(str(i) for i in range(60)) + "\n"
    oversized_rows_id = _seed_dataset(
        db_manager,
        storage,
        payload=too_many_rows_csv.encode("utf-8"),
        extension=".csv",
    )

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        service = DatasetInspectionService(
            DatasetAccessService(repository=repo, storage=storage, settings=settings)
        )

        with pytest.raises(InvalidDatasetIdError):
            service.load_stored_dataset("not-a-uuid")

        with pytest.raises(DatasetNotFoundError):
            service.load_stored_dataset(str(uuid4()))

        with pytest.raises(DatasetNotReadyError):
            service.load_stored_dataset(not_ready_id)

        with pytest.raises(DatasetStorageMissingError) as missing_err:
            service.load_stored_dataset(missing_file_id)
        assert str(settings.storage_dir) not in missing_err.value.message

        with pytest.raises(DatasetValidationError) as malformed_err:
            service.load_stored_dataset(malformed_xlsx_id)
        assert str(settings.storage_dir) not in malformed_err.value.message
        assert "secret-row-value" not in malformed_err.value.message

        with pytest.raises(DatasetValidationError, match="row count"):
            service.load_stored_dataset(oversized_rows_id)


def test_paginated_preview_deterministic_order_bounds_and_strict_json(inspection_env):
    import json

    settings, db_manager, storage = inspection_env
    csv_payload = (
        'id,"user name",café,score,joined_at\n'
        "1,Alice,latte,10.5,2026-01-01\n"
        "2,Bob,mocha,inf,2026-01-02\n"
        "3,Cara,,,-inf\n"
        "4,Dan,tea,42.0,2026-01-04\n"
        "5,Eve,espresso,7.25,2026-01-05\n"
    ).encode()

    dataset_id = _seed_dataset(
        db_manager,
        storage,
        payload=csv_payload,
        display_name="Café Orders",
    )

    with db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        service = DatasetInspectionService(
            DatasetAccessService(repository=repo, storage=storage, settings=settings)
        )

        page_1 = service.get_preview(dataset_id, page=1, page_size=2)
        assert page_1.page == 1
        assert page_1.page_size == 2
        assert page_1.offset == 0
        assert page_1.total_rows == 5
        assert page_1.total_pages == 3
        assert page_1.preview_rows == 2
        assert page_1.has_previous is False
        assert page_1.has_next is True
        assert page_1.columns == ["id", "user name", "café", "score", "joined_at"]
        assert "score" in page_1.column_dtypes
        assert [row["id"] for row in page_1.rows] == [1, 2]
        assert page_1.rows[1]["score"] is None  # +inf sanitized to None

        page_3 = service.get_preview(dataset_id, page=3, page_size=2)
        assert page_3.page == 3
        assert page_3.offset == 4
        assert page_3.preview_rows == 1
        assert page_3.has_previous is True
        assert page_3.has_next is False
        assert page_3.rows[0]["id"] == 5

        # Page beyond total_pages returns empty rows cleanly
        beyond = service.get_preview(dataset_id, page=10, page_size=2)
        assert beyond.rows == []
        assert beyond.preview_rows == 0
        assert beyond.total_rows == 5
        assert beyond.total_pages == 3
        assert beyond.has_next is False

        # Strict RFC 8259 JSON compliance across all values (no NaN / Infinity)
        dumped = page_1.model_dump(mode="json")
        assert json.dumps(dumped, allow_nan=False)

        # Invalid pagination parameters rejected
        with pytest.raises(DatasetValidationError, match="page_size"):
            service.get_preview(dataset_id, page=1, page_size=101)
        with pytest.raises(DatasetValidationError, match="page_size"):
            service.get_preview(dataset_id, page=1, page_size=0)
        with pytest.raises(DatasetValidationError, match="page"):
            service.get_preview(dataset_id, page=0, page_size=10)
        with pytest.raises(DatasetValidationError, match="offset"):
            service.get_preview(dataset_id, rows=10, offset=-1)
