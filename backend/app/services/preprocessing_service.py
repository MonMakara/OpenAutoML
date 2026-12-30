"""Application service coordinating preprocessing options, preview, validation, and persistence."""

from collections import OrderedDict
from threading import Lock
from typing import Any
from uuid import UUID

from app.core.database import DatabaseManager
from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.preprocessing.common import (
    MAX_BINNING_BINS,
    MAX_CONFIG_IMPORT_BYTES,
    MAX_GENERATED_FEATURES,
    MAX_INTERACTION_PAIRS,
    MAX_ONEHOT_CARDINALITY,
    MAX_POLY_COLUMNS,
    MAX_POLY_DEGREE,
    MAX_PREPROCESSING_STEPS,
    MAX_PREVIEW_DISPLAY_ROWS,
    MAX_PREVIEW_ROWS_SAMPLE,
    PREPROCESSING_SCHEMA_VERSION,
    STEP_STAGE_ORDER,
    PreprocessingError,
)
from app.ml_engine.preprocessing.config import (
    OPERATION_CATALOG,
    PreprocessingConfig,
    validate_preprocessing_config,
)
from app.ml_engine.preprocessing.duplicates import DUPLICATE_LEAKAGE_NOTE
from app.ml_engine.preprocessing.portability import (
    export_preprocessing_config_json,
    import_preprocessing_config_json,
)
from app.ml_engine.preprocessing.preview import generate_preprocessing_preview
from app.ml_engine.preprocessing.recommendations import generate_preprocessing_recommendations
from app.ml_engine.preprocessing.scaling import SCALING_GUIDANCE
from app.models.preprocessing import PreprocessingConfiguration
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.preprocessing_repository import (
    PreprocessingConfigCreateParams,
    PreprocessingConfigUpdateParams,
    SQLAlchemyPreprocessingConfigRepository,
)
from app.schemas.common import PaginationMeta
from app.schemas.preprocessing import (
    PreprocessingConfigDeleteResponse,
    PreprocessingConfigListResponse,
    PreprocessingConfigRecordResponse,
    PreprocessingConfigUpdateRequest,
    PreprocessingOptionsResponse,
)
from app.services.dataset_access import DatasetAccessService, validate_dataset_id
from app.services.exceptions import DatasetValidationError, ServiceError


class PreprocessingConfigNotFoundError(ServiceError):
    def __init__(self, message: str = "Preprocessing configuration not found.") -> None:
        super().__init__(message, code="PREPROCESSING_CONFIG_NOT_FOUND", status_code=404)


def _validate_config_id(configuration_id: str) -> str:
    try:
        return str(UUID(str(configuration_id).strip()))
    except (ValueError, AttributeError) as exc:
        raise DatasetValidationError(
            "Invalid preprocessing configuration identifier format."
        ) from exc


def _to_record_response(
    record: PreprocessingConfiguration,
    current_dataset_checksum: str | None,
) -> PreprocessingConfigRecordResponse:
    parsed = PreprocessingConfig.model_validate_json(record.config_json)
    parsed = parsed.model_copy(
        update={
            "dataset_id": record.dataset_id,
            "dataset_checksum": record.dataset_checksum,
            "name": record.name,
            "description": record.description,
            "version": record.version,
            "created_at": record.created_at.isoformat(),
            "updated_at": record.updated_at.isoformat(),
        }
    )
    matches = (
        current_dataset_checksum is not None and record.dataset_checksum == current_dataset_checksum
    )
    return PreprocessingConfigRecordResponse(
        id=record.id,
        dataset_id=record.dataset_id,
        dataset_checksum=record.dataset_checksum,
        checksum_matches_dataset=matches,
        name=record.name,
        description=record.description,
        schema_version=record.schema_version,
        version=record.version,
        target_column=record.target_column,
        config=parsed,
        created_at=record.created_at.isoformat(),
        updated_at=record.updated_at.isoformat(),
    )


class PreprocessingCache:
    """Bounded LRU cache for read-only preprocessing options & recommendations."""

    def __init__(self, max_entries: int = 64) -> None:
        self._max_entries = max(1, max_entries)
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[Any, ...]) -> Any | None:
        with self._lock:
            if key not in self._entries:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return self._entries[key]

    def set(self, key: tuple[Any, ...], value: Any) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


class PreprocessingService:
    """Orchestrates preprocessing analysis, validation, previews, and SQLite persistence."""

    def __init__(
        self,
        access_service: DatasetAccessService,
        db_manager: DatabaseManager,
        cache: PreprocessingCache | None = None,
    ) -> None:
        self._access = access_service
        self._db = db_manager
        self._cache = cache

    def get_options(self, dataset_id: str) -> PreprocessingOptionsResponse:
        record, _ = self._access.get_ready_dataset_path(dataset_id)
        cache_key = (record.id, record.sha256_checksum, record.file_size_bytes, "options")
        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        record, df = self._access.load_ready_dataframe(dataset_id)
        profile = analyze_dataset(df)

        operations = [
            {
                "operation": spec.operation,
                "category": spec.category,
                "stage": STEP_STAGE_ORDER[spec.category],
                "label": spec.label,
                "description": spec.description,
                "requires_columns": spec.requires_columns,
                "allowed_column_types": list(spec.allowed_column_types),
                "target_only": spec.target_only,
                "is_row_level": spec.is_row_level,
                "is_learned": spec.is_learned,
                "inference_compatible": spec.inference_compatible,
            }
            for spec in OPERATION_CATALOG.values()
        ]
        operations.sort(key=lambda o: (o["stage"], o["operation"]))

        response = PreprocessingOptionsResponse(
            dataset_id=record.id,
            display_name=record.display_name,
            dataset_checksum=record.sha256_checksum,
            row_count=profile["row_count"],
            column_count=profile["column_count"],
            columns=profile["columns"],
            stage_order=dict(STEP_STAGE_ORDER),
            operations=operations,
            limits={
                "max_steps": MAX_PREPROCESSING_STEPS,
                "max_generated_features": MAX_GENERATED_FEATURES,
                "max_onehot_cardinality": MAX_ONEHOT_CARDINALITY,
                "max_poly_degree": MAX_POLY_DEGREE,
                "max_poly_columns": MAX_POLY_COLUMNS,
                "max_interaction_pairs": MAX_INTERACTION_PAIRS,
                "max_binning_bins": MAX_BINNING_BINS,
                "max_preview_rows_sample": MAX_PREVIEW_ROWS_SAMPLE,
                "max_preview_display_rows": MAX_PREVIEW_DISPLAY_ROWS,
                "max_config_import_bytes": MAX_CONFIG_IMPORT_BYTES,
            },
            guidance={
                "scaling": SCALING_GUIDANCE,
                "duplicates": DUPLICATE_LEAKAGE_NOTE,
            },
        )
        if self._cache is not None:
            self._cache.set(cache_key, response)
        return response

    def get_recommendations(
        self, dataset_id: str, target_column: str | None = None
    ) -> dict[str, Any]:
        record, _ = self._access.get_ready_dataset_path(dataset_id)
        cache_key = (
            record.id,
            record.sha256_checksum,
            record.file_size_bytes,
            "recommendations",
            target_column,
        )
        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        record, df = self._access.load_ready_dataframe(dataset_id)
        if target_column is not None and target_column not in df.columns:
            raise DatasetValidationError(
                f"Target column '{target_column}' does not exist in dataset."
            )
        result = generate_preprocessing_recommendations(
            df,
            dataset_id=record.id,
            dataset_checksum=record.sha256_checksum,
            target_column=target_column,
        )
        if self._cache is not None:
            self._cache.set(cache_key, result)
        return result

    def validate_config(self, dataset_id: str, config: PreprocessingConfig) -> dict[str, Any]:
        record, df = self._access.load_ready_dataframe(dataset_id)
        return validate_preprocessing_config(
            config,
            df,
            dataset_checksum=record.sha256_checksum,
        )

    def preview_config(
        self,
        dataset_id: str,
        config: PreprocessingConfig,
        *,
        max_sample_rows: int = MAX_PREVIEW_ROWS_SAMPLE,
        display_rows: int = 10,
    ) -> dict[str, Any]:
        _, df = self._access.load_ready_dataframe(dataset_id)
        try:
            return generate_preprocessing_preview(
                df,
                config,
                max_sample_rows=max_sample_rows,
                display_rows=display_rows,
            )
        except PreprocessingError as exc:
            raise DatasetValidationError(str(exc)) from exc

    def create_configuration(
        self, dataset_id: str, config: PreprocessingConfig
    ) -> PreprocessingConfigRecordResponse:
        record, df = self._access.load_ready_dataframe(dataset_id)
        validation = validate_preprocessing_config(
            config, df, dataset_checksum=record.sha256_checksum
        )
        if not validation["valid"]:
            first_msg = validation["errors"][0]["message"]
            raise DatasetValidationError(f"Configuration validation failed: {first_msg}")

        normalized = config.model_copy(
            update={
                "schema_version": PREPROCESSING_SCHEMA_VERSION,
                "dataset_id": record.id,
                "dataset_checksum": record.sha256_checksum,
                "version": 1,
            }
        )

        with self._db.session_scope() as session:
            repo = SQLAlchemyPreprocessingConfigRepository(session)
            created = repo.create(
                PreprocessingConfigCreateParams(
                    dataset_id=record.id,
                    dataset_checksum=record.sha256_checksum,
                    name=normalized.name,
                    description=normalized.description,
                    schema_version=normalized.schema_version,
                    target_column=normalized.target_column,
                    config_json=normalized.model_dump_json(),
                )
            )
            return _to_record_response(created, record.sha256_checksum)

    def list_configurations(
        self,
        dataset_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> PreprocessingConfigListResponse:
        record = self._access.get_dataset_or_raise(dataset_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyPreprocessingConfigRepository(session)
            items, total = repo.list_by_dataset(record.id, limit=limit, offset=offset)
            responses = [_to_record_response(item, record.sha256_checksum) for item in items]
            return PreprocessingConfigListResponse(
                items=responses,
                pagination=PaginationMeta(
                    total=total,
                    limit=limit,
                    offset=offset,
                    has_more=(offset + len(responses)) < total,
                ),
            )

    def get_configuration(self, configuration_id: str) -> PreprocessingConfigRecordResponse:
        norm_id = _validate_config_id(configuration_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyPreprocessingConfigRepository(session)
            cfg_rec = repo.get_by_id(norm_id)
            if cfg_rec is None:
                raise PreprocessingConfigNotFoundError()
            ds_repo = SQLAlchemyDatasetRepository(session)
            ds_rec = ds_repo.get_by_id(cfg_rec.dataset_id)
            return _to_record_response(cfg_rec, ds_rec.sha256_checksum if ds_rec else None)

    def update_configuration(
        self,
        configuration_id: str,
        payload: PreprocessingConfigUpdateRequest,
    ) -> PreprocessingConfigRecordResponse:
        norm_id = _validate_config_id(configuration_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyPreprocessingConfigRepository(session)
            existing = repo.get_by_id(norm_id)
            if existing is None:
                raise PreprocessingConfigNotFoundError()
            dataset_id = existing.dataset_id

        ds_record, df = self._access.load_ready_dataframe(validate_dataset_id(dataset_id))

        config_json: str | None = None
        new_name = payload.name
        new_desc = payload.description
        update_target = False
        new_target: str | None = None

        if payload.config is not None:
            validation = validate_preprocessing_config(
                payload.config, df, dataset_checksum=ds_record.sha256_checksum
            )
            if not validation["valid"]:
                first_msg = validation["errors"][0]["message"]
                raise DatasetValidationError(f"Configuration validation failed: {first_msg}")
            normalized = payload.config.model_copy(
                update={
                    "dataset_id": ds_record.id,
                    "dataset_checksum": ds_record.sha256_checksum,
                    "name": new_name or payload.config.name,
                    "description": new_desc if new_desc is not None else payload.config.description,
                }
            )
            config_json = normalized.model_dump_json()
            new_name = normalized.name
            new_desc = normalized.description
            update_target = True
            new_target = normalized.target_column

        with self._db.session_scope() as session:
            repo = SQLAlchemyPreprocessingConfigRepository(session)
            updated = repo.update(
                norm_id,
                PreprocessingConfigUpdateParams(
                    name=new_name,
                    description=new_desc,
                    target_column=new_target,
                    update_target_column=update_target,
                    config_json=config_json,
                    dataset_checksum=ds_record.sha256_checksum,
                ),
            )
            if updated is None:
                raise PreprocessingConfigNotFoundError()
            return _to_record_response(updated, ds_record.sha256_checksum)

    def duplicate_configuration(
        self,
        configuration_id: str,
        *,
        new_name: str | None = None,
    ) -> PreprocessingConfigRecordResponse:
        norm_id = _validate_config_id(configuration_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyPreprocessingConfigRepository(session)
            cloned = repo.duplicate(norm_id, new_name=new_name)
            if cloned is None:
                raise PreprocessingConfigNotFoundError()
            ds_repo = SQLAlchemyDatasetRepository(session)
            ds_rec = ds_repo.get_by_id(cloned.dataset_id)
            return _to_record_response(cloned, ds_rec.sha256_checksum if ds_rec else None)

    def delete_configuration(self, configuration_id: str) -> PreprocessingConfigDeleteResponse:
        norm_id = _validate_config_id(configuration_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyPreprocessingConfigRepository(session)
            deleted = repo.delete(norm_id)
            if not deleted:
                raise PreprocessingConfigNotFoundError()
            return PreprocessingConfigDeleteResponse(id=norm_id, deleted=True)

    def export_configuration(self, configuration_id: str) -> tuple[bytes, str]:
        record_resp = self.get_configuration(configuration_id)
        return export_preprocessing_config_json(record_resp.config)

    def import_configuration(
        self,
        dataset_id: str,
        raw_bytes: bytes,
        *,
        filename: str | None = None,
    ) -> dict[str, Any]:
        record, df = self._access.load_ready_dataframe(dataset_id)
        try:
            return import_preprocessing_config_json(
                raw_bytes,
                df,
                dataset_id=record.id,
                dataset_checksum=record.sha256_checksum,
                filename=filename,
            )
        except PreprocessingError as exc:
            raise DatasetValidationError(str(exc)) from exc
