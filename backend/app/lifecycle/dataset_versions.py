"""Immutable dataset version tracking reusing LocalStorageService and dataset loader (AML-120)."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, BinaryIO

from sqlalchemy import func, select

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService, sanitize_filename
from app.lifecycle.exceptions import DatasetVersionError, LifecycleNotFoundError
from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.dataset_loader import load_dataset
from app.ml_engine.exceptions import DatasetError
from app.models.dataset import Dataset, DatasetStatus, utc_now
from app.models.experiment import Experiment
from app.models.lifecycle import DatasetVersion
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".xlsx"})
MAX_VERSION_DESCRIPTION_LEN = 1000


def compute_schema_fingerprint(schema_columns: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 fingerprint of ordered column names and inferred types."""
    normalized = [
        {"name": str(c.get("name", "")), "type": str(c.get("inferred_type", "unknown"))}
        for c in schema_columns
    ]
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _extract_schema_summary(
    storage: StorageService, storage_key: str, file_format: str, settings: Settings
) -> tuple[int, int, str, dict[str, Any]]:
    """Load and profile a stored dataset file within configured limits without mutating it."""
    path = storage.resolve_safe_path("datasets", storage_key)
    df = load_dataset(
        path,
        max_rows=settings.max_dataset_rows,
        max_columns=settings.max_dataset_columns,
        max_xlsx_uncompressed_bytes=settings.max_xlsx_uncompressed_mb * 1024 * 1024,
        max_xlsx_members=settings.max_xlsx_zip_members,
        max_xlsx_compression_ratio=settings.max_xlsx_compression_ratio,
    )
    profile = analyze_dataset(df)
    cols = []
    num_summary: dict[str, Any] = {}
    for c in profile.get("columns", []):
        col_name = c["name"]
        col_type = c.get("detected_type") or c.get("inferred_type") or "unknown"
        cols.append(
            {
                "name": col_name,
                "inferred_type": col_type,
                "missing_count": c.get("missing_count", 0),
                "unique_count": c.get("unique_count", 0),
            }
        )
        stats = {
            k: c[k]
            for k in ("min", "max", "mean", "median", "std", "q1", "q3")
            if c.get(k) is not None
        }
        if stats:
            num_summary[col_name] = stats
    fp = compute_schema_fingerprint(cols)
    schema_payload = {
        "file_format": file_format,
        "row_count": int(profile.get("row_count", len(df))),
        "column_count": int(profile.get("column_count", len(df.columns))),
        "duplicate_row_count": int(profile.get("duplicate_row_count", 0)),
        "columns": cols,
        "numerical_summary": num_summary,
    }
    return int(len(df)), int(len(df.columns)), fp, schema_payload


class DatasetVersionService:
    """Manages immutable dataset versions with atomic upload cleanup & backward compatibility."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        settings: Settings,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service
        self._settings = settings

    def _to_api_dict(self, session: Any, ver: DatasetVersion) -> dict[str, Any]:
        ref_count = int(
            session.scalar(
                select(func.count())
                .select_from(Experiment)
                .where(
                    (Experiment.dataset_version_id == ver.id)
                    | (
                        (Experiment.dataset_id == ver.dataset_id)
                        & (Experiment.dataset_checksum == ver.sha256_checksum)
                    )
                )
            )
            or 0
        )
        file_available = False
        try:
            file_available = self._storage.exists("datasets", ver.storage_key)
        except StorageError:
            file_available = False

        effective_status = ver.status if file_available else "missing"
        schema_data = json.loads(ver.schema_json) if ver.schema_json else {}
        return {
            "id": ver.id,
            "dataset_id": ver.dataset_id,
            "version_number": ver.version_number,
            "original_filename": ver.original_filename,
            "display_name": ver.display_name,
            "file_format": ver.file_format,
            "file_size_bytes": ver.file_size_bytes,
            "sha256_checksum": ver.sha256_checksum,
            "row_count": ver.row_count,
            "column_count": ver.column_count,
            "schema_fingerprint": ver.schema_fingerprint,
            "columns": schema_data.get("columns", []),
            "description": ver.description,
            "status": effective_status,
            "file_available": file_available,
            "referenced_experiment_count": ref_count,
            "created_at": ver.created_at.isoformat(),
        }

    def ensure_initial_version(self, dataset_id: str) -> str:
        """Ensure an existing Dataset has an immutable v1 DatasetVersion record; return v1 ID."""
        with self._db.session_scope() as session:
            ds = session.get(Dataset, dataset_id)
            if ds is None:
                raise LifecycleNotFoundError(f"Dataset '{dataset_id}' not found.")
            repo = SQLAlchemyLifecycleRepository(session)
            existing = repo.list_dataset_versions(dataset_id)
            if existing:
                return existing[-1].id

            fp = ""
            schema_payload: dict[str, Any] = {}
            status = "active"
            try:
                if self._storage.exists("datasets", ds.storage_key):
                    _, _, fp, schema_payload = _extract_schema_summary(
                        self._storage, ds.storage_key, ds.file_format, self._settings
                    )
                else:
                    status = "missing"
            except Exception:  # noqa: BLE001
                logger.debug("Could not profile legacy dataset %s during v1 backfill", dataset_id)

            v1 = repo.create_dataset_version(
                DatasetVersion(
                    dataset_id=ds.id,
                    version_number=repo.next_dataset_version_number(ds.id),
                    original_filename=ds.original_filename,
                    display_name=f"{ds.display_name} (v1)",
                    file_format=ds.file_format,
                    file_size_bytes=ds.file_size_bytes,
                    storage_key=ds.storage_key,
                    sha256_checksum=ds.sha256_checksum,
                    row_count=ds.row_count,
                    column_count=ds.column_count,
                    schema_fingerprint=fp,
                    schema_json=json.dumps(schema_payload, allow_nan=False),
                    description="Initial dataset version.",
                    status=status,
                )
            )
            return v1.id

    def upload_new_version(
        self,
        dataset_id: str,
        *,
        stream: BinaryIO,
        original_filename: str,
        description: str = "",
        display_name: str | None = None,
        activate: bool = False,
    ) -> dict[str, Any]:
        """Upload and register a new immutable version under an existing logical Dataset."""
        if len(description) > MAX_VERSION_DESCRIPTION_LEN:
            raise DatasetVersionError(
                f"Version description cannot exceed {MAX_VERSION_DESCRIPTION_LEN} characters."
            )
        safe_name = sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise DatasetVersionError(
                f"Unsupported dataset file format '{ext}'. Supported formats: .csv, .xlsx."
            )
        file_format = ext.lstrip(".")

        # Ensure v1 exists before allocating v2+
        self.ensure_initial_version(dataset_id)

        stored_key: str | None = None
        try:
            stored = self._storage.save_stream(
                "datasets",
                stream,
                extension=ext,
                max_file_size_bytes=self._settings.max_upload_size_bytes,
            )
            stored_key = stored.storage_key
            row_count, col_count, fp, schema_payload = _extract_schema_summary(
                self._storage, stored.storage_key, file_format, self._settings
            )

            with self._db.session_scope() as session:
                ds = session.get(Dataset, dataset_id)
                if ds is None or ds.status != DatasetStatus.READY.value:
                    raise DatasetVersionError("Target dataset is missing or not in ready state.")
                repo = SQLAlchemyLifecycleRepository(session)
                ver_num = repo.next_dataset_version_number(dataset_id)
                ver_display = (
                    " ".join(display_name.strip().split())[:120]
                    if display_name and display_name.strip()
                    else f"{ds.display_name} (v{ver_num})"
                )
                ver = repo.create_dataset_version(
                    DatasetVersion(
                        dataset_id=dataset_id,
                        version_number=ver_num,
                        original_filename=safe_name,
                        display_name=ver_display,
                        file_format=file_format,
                        file_size_bytes=stored.size_bytes,
                        storage_key=stored.storage_key,
                        sha256_checksum=stored.sha256_checksum,
                        row_count=row_count,
                        column_count=col_count,
                        schema_fingerprint=fp,
                        schema_json=json.dumps(schema_payload, allow_nan=False),
                        description=description.strip(),
                        status="active",
                    )
                )
                if activate:
                    ds.storage_key = stored.storage_key
                    ds.sha256_checksum = stored.sha256_checksum
                    ds.file_format = file_format
                    ds.file_size_bytes = stored.size_bytes
                    ds.row_count = row_count
                    ds.column_count = col_count
                    ds.updated_at = utc_now()
                return self._to_api_dict(session, ver)
        except (DatasetError, StorageError) as exc:
            if stored_key is not None:
                try:
                    self._storage.delete_file("datasets", stored_key)
                except StorageError:
                    logger.debug("Cleanup skipped for failed version upload key")
            raise DatasetVersionError(str(exc)) from exc
        except Exception:
            if stored_key is not None:
                try:
                    self._storage.delete_file("datasets", stored_key)
                except StorageError:
                    logger.debug("Cleanup skipped for failed version upload key")
            raise

    def list_versions(self, dataset_id: str) -> list[dict[str, Any]]:
        self.ensure_initial_version(dataset_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            versions = repo.list_dataset_versions(dataset_id)
            return [self._to_api_dict(session, v) for v in versions]

    def get_version(self, dataset_id: str, version_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            ver = SQLAlchemyLifecycleRepository(session).get_dataset_version(version_id)
            if ver is None or ver.dataset_id != dataset_id:
                raise LifecycleNotFoundError(
                    f"Dataset version '{version_id}' not found for dataset '{dataset_id}'."
                )
            return self._to_api_dict(session, ver)

    def restore_version_access(self, dataset_id: str, version_id: str) -> dict[str, Any]:
        """Restore access to a retained historical dataset version without deleting newer ones."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            ver = repo.get_dataset_version(version_id)
            if ver is None or ver.dataset_id != dataset_id:
                raise LifecycleNotFoundError(
                    f"Dataset version '{version_id}' not found for dataset '{dataset_id}'."
                )
            if not self._storage.exists("datasets", ver.storage_key):
                ver.status = "missing"
                raise DatasetVersionError(
                    "Stored file for this historical dataset version is no longer available."
                )
            ver.status = "active"
            ds = session.get(Dataset, dataset_id)
            if ds is not None:
                ds.storage_key = ver.storage_key
                ds.sha256_checksum = ver.sha256_checksum
                ds.file_format = ver.file_format
                ds.file_size_bytes = ver.file_size_bytes
                ds.row_count = ver.row_count
                ds.column_count = ver.column_count
                ds.updated_at = utc_now()
            return self._to_api_dict(session, ver)

    def select_version_for_experiment(self, experiment_id: str, version_id: str) -> dict[str, Any]:
        """Bind an editable Experiment to a specific verified DatasetVersion."""
        with self._db.session_scope() as session:
            exp = session.get(Experiment, experiment_id)
            if exp is None:
                raise LifecycleNotFoundError(f"Experiment '{experiment_id}' not found.")
            repo = SQLAlchemyLifecycleRepository(session)
            ver = repo.get_dataset_version(version_id)
            if ver is None or ver.dataset_id != exp.dataset_id:
                raise DatasetVersionError(
                    "Selected dataset version does not belong to this experiment's dataset."
                )
            if not self._storage.exists("datasets", ver.storage_key):
                raise DatasetVersionError("Stored file for selected dataset version is missing.")
            exp.dataset_version_id = ver.id
            exp.dataset_checksum = ver.sha256_checksum
            exp.updated_at = utc_now()
            repo.add_activity_event(
                experiment_id=exp.id,
                event_type="dataset_version_selected",
                actor_type="user",
                related_entity_type="dataset_version",
                related_entity_id=ver.id,
                summary=f"Selected dataset version v{ver.version_number} ({ver.sha256_checksum[:12]}).",
            )
            return self._to_api_dict(session, ver)
