"""Dataset inspection service for stored dataset loading, preview, and analysis (AML-022).

Reuses the shared Milestone 2A `DatasetAccessService` boundary so UUID validation,
repository lookup, `ready` lifecycle checks, storage containment, and `load_dataset`
resource limits remain centralized with zero duplicated database or storage logic.
"""

from collections import OrderedDict
from dataclasses import dataclass
import logging
import math
from threading import Lock
from typing import Any
from uuid import UUID

import pandas as pd

from app.core.database import DatabaseError
from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.dataset_loader import get_dataset_preview
from app.ml_engine.exceptions import DatasetError
from app.models.dataset import Dataset, DatasetFormat
from app.schemas.dataset import (
    DEFAULT_PREVIEW_ROWS,
    MAX_PREVIEW_ROWS,
    DatasetAnalysisResponse,
    DatasetPreviewResponse,
)
from app.services.dataset_access import DatasetAccessService
from app.services.exceptions import DatasetValidationError, ServiceError

logger = logging.getLogger(__name__)

_DEFAULT_ANALYSIS_CACHE_SIZE = 16


class AnalysisCache:
    """Bounded in-process LRU cache for dataset profiling results.

    Keyed by immutable content identity `(dataset_id, sha256_checksum, file_size_bytes,
    storage_key)`. Callers must always verify live DB record existence, `ready` status,
    and backing file availability BEFORE reading from this cache so deleted or
    non-ready datasets can never return stale results.
    """

    def __init__(self, max_entries: int = _DEFAULT_ANALYSIS_CACHE_SIZE) -> None:
        self._max_entries = max(1, max_entries)
        self._store: OrderedDict[tuple[str, str, int, str], dict[str, Any]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: tuple[str, str, int, str]) -> dict[str, Any] | None:
        with self._lock:
            value = self._store.get(key)
            if value is not None:
                self._store.move_to_end(key)
            return value

    def set(self, key: tuple[str, str, int, str], value: dict[str, Any]) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


@dataclass(frozen=True)
class LoadedDataset:
    """Validated dataset metadata paired with its bounded loaded DataFrame."""

    record: Dataset
    dataframe: pd.DataFrame


class DatasetInspectionService:
    """Coordinates read-only loading, paginated preview, and profiling of stored datasets."""

    def __init__(
        self,
        access_service: DatasetAccessService,
        analysis_cache: AnalysisCache | None = None,
    ) -> None:
        self._access_service = access_service
        self._analysis_cache = analysis_cache

    def load_stored_dataset(self, dataset_id: str) -> LoadedDataset:
        """Retrieve metadata, verify storage availability, and load a bounded DataFrame.

        Raises structured `ServiceError` subclasses without exposing absolute OS paths
        or raw dataset cell contents in error responses or logs.
        """
        try:
            record, dataframe = self._access_service.load_ready_dataframe(dataset_id)
        except DatabaseError as exc:
            logger.exception("Database failure while loading dataset for inspection.")
            raise ServiceError(
                "Unable to access dataset metadata.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc

        return LoadedDataset(record=record, dataframe=dataframe)

    def get_preview(
        self,
        dataset_id: str,
        *,
        page: int | None = None,
        page_size: int | None = None,
        rows: int | None = None,
        offset: int | None = None,
    ) -> DatasetPreviewResponse:
        """Return a bounded, deterministically ordered preview page as strict JSON.

        Supports both page-based (`page`, `page_size`) and offset-based (`rows`, `offset`)
        pagination while enforcing `1 <= page_size <= MAX_PREVIEW_ROWS`.
        """
        effective_page_size = (
            page_size
            if page_size is not None
            else (rows if rows is not None else DEFAULT_PREVIEW_ROWS)
        )
        if effective_page_size < 1 or effective_page_size > MAX_PREVIEW_ROWS:
            raise DatasetValidationError(
                f"page_size must be between 1 and {MAX_PREVIEW_ROWS}, got {effective_page_size}."
            )

        if page is not None:
            if page < 1:
                raise DatasetValidationError("page must be at least 1.")
            effective_page = page
            effective_offset = (page - 1) * effective_page_size
        else:
            effective_offset = offset if offset is not None else 0
            if effective_offset < 0:
                raise DatasetValidationError("offset must be non-negative.")
            effective_page = (effective_offset // effective_page_size) + 1

        loaded = self.load_stored_dataset(dataset_id)
        df = loaded.dataframe
        preview_data = get_dataset_preview(
            df,
            num_rows=effective_page_size,
            offset=effective_offset,
        )

        total_rows = int(len(df))
        total_pages = math.ceil(total_rows / effective_page_size) if total_rows > 0 else 0
        column_dtypes = {str(col): str(df.iloc[:, idx].dtype) for idx, col in enumerate(df.columns)}

        return DatasetPreviewResponse(
            dataset_id=UUID(loaded.record.id),
            columns=preview_data["columns"],
            rows=preview_data["rows"],
            total_rows=total_rows,
            preview_rows=preview_data["preview_rows"],
            offset=effective_offset,
            page=effective_page,
            page_size=effective_page_size,
            total_pages=total_pages,
            has_previous=effective_offset > 0,
            has_next=(effective_offset + preview_data["preview_rows"]) < total_rows,
            column_dtypes=column_dtypes,
        )

    def get_analysis(self, dataset_id: str) -> DatasetAnalysisResponse:
        """Compute or retrieve cached basic dataset profiling for a `ready` dataset.

        Live metadata and storage availability are always verified before consulting
        the bounded in-process cache so deleted/non-ready datasets fail immediately
        and renamed display names are always reflected fresh.
        """
        try:
            record, _safe_path = self._access_service.get_ready_dataset_path(dataset_id)
        except DatabaseError as exc:
            logger.exception("Database failure while checking dataset before analysis.")
            raise ServiceError(
                "Unable to access dataset metadata.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc

        cache_key = (
            record.id,
            record.sha256_checksum,
            record.file_size_bytes,
            record.storage_key,
        )

        cached = self._analysis_cache.get(cache_key) if self._analysis_cache is not None else None
        if cached is None:
            loaded = self.load_stored_dataset(dataset_id)
            try:
                cached = analyze_dataset(loaded.dataframe)
            except DatasetError as exc:
                raise DatasetValidationError(str(exc)) from exc
            if self._analysis_cache is not None:
                self._analysis_cache.set(cache_key, cached)

        return DatasetAnalysisResponse(
            dataset_id=UUID(record.id),
            display_name=record.display_name,
            file_format=DatasetFormat(record.file_format),
            file_size_bytes=record.file_size_bytes,
            **cached,
        )
