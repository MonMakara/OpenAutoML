"""Centralized FastAPI dependency providers backed by application state."""

from collections.abc import Generator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import LocalStorageService, StorageService
from app.repositories.dataset_repository import DatasetRepository, SQLAlchemyDatasetRepository
from app.services.dataset_access import DatasetAccessService


def get_app_settings(request: Request) -> Settings:
    """Return the active Settings bound to the FastAPI application."""
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    """Return the active DatabaseManager bound to the FastAPI application."""
    return request.app.state.db_manager


def get_storage_service(request: Request) -> StorageService:
    """Return the active StorageService bound to the FastAPI application."""
    return request.app.state.storage_service


def get_db_session(
    db_manager: DatabaseManager = Depends(get_db_manager),  # noqa: B008
) -> Generator[Session, None, None]:
    """Yield a managed SQLAlchemy Session scoped to the current HTTP request."""
    yield from db_manager.get_session()


def get_dataset_repository(
    session: Session = Depends(get_db_session),  # noqa: B008
) -> DatasetRepository:
    """Provide a DatasetRepository bound to the current request session."""
    return SQLAlchemyDatasetRepository(session)


def get_dataset_access_service(
    repository: DatasetRepository = Depends(get_dataset_repository),  # noqa: B008
    storage: StorageService = Depends(get_storage_service),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> DatasetAccessService:
    """Provide the shared DatasetAccessService for read/validation flows."""
    return DatasetAccessService(repository=repository, storage=storage, settings=settings)


def create_default_storage_service(settings: Settings) -> LocalStorageService:
    """Instantiate the default LocalStorageService from Settings."""
    return LocalStorageService.from_settings(settings)
