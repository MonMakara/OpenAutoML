"""Dataset inspection service for stored dataset loading, preview, and analysis (AML-022).

Reuses the shared Milestone 2A `DatasetAccessService` boundary so UUID validation,
repository lookup, `ready` lifecycle checks, storage containment, and `load_dataset`
resource limits remain centralized with zero duplicated database or storage logic.
"""

from dataclasses import dataclass
import logging

import pandas as pd

from app.core.database import DatabaseError
from app.models.dataset import Dataset
from app.services.dataset_access import DatasetAccessService
from app.services.exceptions import ServiceError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedDataset:
    """Validated dataset metadata paired with its bounded loaded DataFrame."""

    record: Dataset
    dataframe: pd.DataFrame


class DatasetInspectionService:
    """Coordinates read-only loading, paginated preview, and profiling of stored datasets."""

    def __init__(self, access_service: DatasetAccessService) -> None:
        self._access_service = access_service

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
