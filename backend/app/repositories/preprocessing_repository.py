"""Repository interface and SQLAlchemy implementation for preprocessing configurations."""

from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.models.dataset import utc_now
from app.models.preprocessing import PreprocessingConfiguration

DEFAULT_CONFIG_LIST_LIMIT = 20
MAX_CONFIG_LIST_LIMIT = 100


@dataclass(frozen=True)
class PreprocessingConfigCreateParams:
    dataset_id: str
    dataset_checksum: str
    name: str
    description: str
    schema_version: str
    target_column: str | None
    config_json: str


@dataclass(frozen=True)
class PreprocessingConfigUpdateParams:
    name: str | None = None
    description: str | None = None
    target_column: str | None = None
    update_target_column: bool = False
    config_json: str | None = None
    dataset_checksum: str | None = None


class PreprocessingConfigRepository(Protocol):
    def create(self, params: PreprocessingConfigCreateParams) -> PreprocessingConfiguration: ...
    def get_by_id(self, config_id: str) -> PreprocessingConfiguration | None: ...
    def list_by_dataset(
        self, dataset_id: str, *, limit: int = DEFAULT_CONFIG_LIST_LIMIT, offset: int = 0
    ) -> tuple[list[PreprocessingConfiguration], int]: ...
    def update(
        self, config_id: str, params: PreprocessingConfigUpdateParams
    ) -> PreprocessingConfiguration | None: ...
    def duplicate(
        self, config_id: str, *, new_name: str | None = None
    ) -> PreprocessingConfiguration | None: ...
    def delete(self, config_id: str) -> bool: ...


class SQLAlchemyPreprocessingConfigRepository:
    """SQLAlchemy 2.x repository; flushes within caller-managed transactions."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, params: PreprocessingConfigCreateParams) -> PreprocessingConfiguration:
        record = PreprocessingConfiguration(
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            name=params.name,
            description=params.description,
            schema_version=params.schema_version,
            version=1,
            target_column=params.target_column,
            config_json=params.config_json,
        )
        self._session.add(record)
        self._session.flush()
        return record

    def get_by_id(self, config_id: str) -> PreprocessingConfiguration | None:
        return self._session.get(PreprocessingConfiguration, config_id)

    def list_by_dataset(
        self,
        dataset_id: str,
        *,
        limit: int = DEFAULT_CONFIG_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[PreprocessingConfiguration], int]:
        bounded_limit = max(1, min(limit, MAX_CONFIG_LIST_LIMIT))
        bounded_offset = max(0, offset)

        total = int(
            self._session.scalar(
                select(func.count())
                .select_from(PreprocessingConfiguration)
                .where(PreprocessingConfiguration.dataset_id == dataset_id)
            )
            or 0
        )
        stmt = (
            select(PreprocessingConfiguration)
            .where(PreprocessingConfiguration.dataset_id == dataset_id)
            .order_by(
                desc(PreprocessingConfiguration.updated_at),
                desc(PreprocessingConfiguration.id),
            )
            .limit(bounded_limit)
            .offset(bounded_offset)
        )
        items = list(self._session.scalars(stmt).all())
        return items, total

    def update(
        self,
        config_id: str,
        params: PreprocessingConfigUpdateParams,
    ) -> PreprocessingConfiguration | None:
        record = self.get_by_id(config_id)
        if record is None:
            return None

        if params.name is not None:
            record.name = params.name
        if params.description is not None:
            record.description = params.description
        if params.update_target_column:
            record.target_column = params.target_column
        if params.config_json is not None:
            record.config_json = params.config_json
        if params.dataset_checksum is not None:
            record.dataset_checksum = params.dataset_checksum

        record.version += 1
        record.updated_at = utc_now()
        self._session.flush()
        return record

    def duplicate(
        self,
        config_id: str,
        *,
        new_name: str | None = None,
    ) -> PreprocessingConfiguration | None:
        source = self.get_by_id(config_id)
        if source is None:
            return None
        clone_name = (new_name or f"{source.name} (Copy)")[:120]
        return self.create(
            PreprocessingConfigCreateParams(
                dataset_id=source.dataset_id,
                dataset_checksum=source.dataset_checksum,
                name=clone_name,
                description=source.description,
                schema_version=source.schema_version,
                target_column=source.target_column,
                config_json=source.config_json,
            )
        )

    def delete(self, config_id: str) -> bool:
        record = self.get_by_id(config_id)
        if record is None:
            return False
        self._session.delete(record)
        self._session.flush()
        return True
