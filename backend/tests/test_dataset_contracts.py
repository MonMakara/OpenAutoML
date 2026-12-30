"""Tests for shared dataset API Pydantic contracts and strict JSON serialization."""

from datetime import UTC, date, datetime
from decimal import Decimal
import json
from uuid import uuid4

import pandas as pd
from pydantic import ValidationError
import pytest

from app.ml_engine.dataset_loader import get_dataset_preview
from app.models.dataset import Dataset, DatasetFormat, DatasetStatus
from app.schemas import (
    DatasetAnalysisResponse,
    DatasetDeleteResponse,
    DatasetListQuery,
    DatasetListResponse,
    DatasetMetadataResponse,
    DatasetPreviewQuery,
    DatasetPreviewResponse,
    DatasetUpdateRequest,
    ErrorResponse,
    PaginationMeta,
)


def test_dataset_metadata_response_from_orm_hides_storage_key():
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
    orm_record = Dataset(
        id=str(uuid4()),
        display_name="Housing Prices",
        original_filename="housing.csv",
        storage_key="a" * 32 + ".csv",
        file_format=DatasetFormat.CSV.value,
        file_size_bytes=2048,
        sha256_checksum="b" * 64,
        row_count=100,
        column_count=6,
        status=DatasetStatus.READY.value,
        created_at=now,
        updated_at=now,
    )

    schema = DatasetMetadataResponse.model_validate(orm_record)
    dumped = schema.model_dump(mode="json")

    assert dumped["display_name"] == "Housing Prices"
    assert dumped["status"] == "ready"
    assert "storage_key" not in dumped
    assert json.dumps(dumped, allow_nan=False)


def test_dataset_update_request_strips_and_rejects_blank():
    valid = DatasetUpdateRequest(display_name="  Cleaned Name  ")
    assert valid.display_name == "Cleaned Name"

    with pytest.raises(ValidationError):
        DatasetUpdateRequest(display_name="   ")


def test_query_and_response_contracts_validate_bounds_and_uuid():
    list_query = DatasetListQuery(limit=25, offset=50, status=DatasetStatus.READY)
    assert list_query.limit == 25

    with pytest.raises(ValidationError):
        DatasetListQuery(limit=101)

    with pytest.raises(ValidationError):
        DatasetPreviewQuery(rows=0)

    with pytest.raises(ValidationError):
        DatasetPreviewQuery(rows=101)

    with pytest.raises(ValidationError):
        DatasetDeleteResponse(id="not-a-uuid")  # type: ignore[arg-type]

    list_response = DatasetListResponse(
        items=[],
        pagination=PaginationMeta(total=0, limit=20, offset=0, has_more=False),
    )
    assert list_response.pagination.has_more is False

    err = ErrorResponse(detail="Dataset not found.", code="DATASET_NOT_FOUND")
    assert err.model_dump() == {
        "detail": "Dataset not found.",
        "code": "DATASET_NOT_FOUND",
        "errors": None,
    }


def test_preview_and_analysis_response_contracts_serialize_dates_decimals_and_objects():
    class CustomObj:
        def __str__(self) -> str:
            return "custom-value"

    df = pd.DataFrame(
        {
            "event_date": [date(2026, 1, 15), None],
            "amount": [Decimal("12.50"), Decimal("NaN")],
            "note": [CustomObj(), b"utf8-bytes"],
        }
    )

    preview_dict = get_dataset_preview(df, num_rows=2, offset=0)
    preview_response = DatasetPreviewResponse(dataset_id=uuid4(), offset=0, **preview_dict)
    dumped_preview = preview_response.model_dump(mode="json")

    assert json.dumps(dumped_preview, allow_nan=False)
    assert dumped_preview["rows"][0]["event_date"] == "2026-01-15"
    assert dumped_preview["rows"][0]["amount"] == 12.5
    assert dumped_preview["rows"][1]["amount"] is None
    assert dumped_preview["rows"][0]["note"] == "custom-value"
    assert dumped_preview["rows"][1]["note"] == "utf8-bytes"

    analysis_response = DatasetAnalysisResponse(
        dataset_id=uuid4(),
        row_count=2,
        column_count=3,
        duplicate_row_count=0,
        total_missing_values=2,
        numerical_columns=[],
        categorical_columns=["event_date", "amount", "note"],
        columns=[],
    )
    assert json.dumps(analysis_response.model_dump(mode="json"), allow_nan=False)
