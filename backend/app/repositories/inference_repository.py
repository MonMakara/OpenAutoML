"""SQLAlchemy repository for privacy-aware prediction runs and model exports (Step 12 / AML-130)."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.storage import StorageError, StorageService
from app.models.dataset import utc_now
from app.models.inference import ModelExport, PredictionRun

DEFAULT_RETENTION_POLICY: dict[str, Any] = {
    "single_prediction_raw_inputs": "not_retained_by_default",
    "batch_input_files": "deleted_immediately_after_processing_unless_retained",
    "prediction_result_files": "retained_locally_until_user_deletion",
    "prediction_metadata": "retained_for_local_audit_until_user_deletion",
    "temporary_files": "cleaned_immediately_on_completion_or_failure",
}


class SQLAlchemyInferenceRepository:
    """Data-access layer for PredictionRun and ModelExport persistence."""

    def __init__(self, session: Session) -> None:
        self._session = session

    # --- Prediction Runs ---
    def create_prediction_run(self, record: PredictionRun) -> PredictionRun:
        if not record.retention_policy_json or record.retention_policy_json == "{}":
            record.retention_policy_json = json.dumps(DEFAULT_RETENTION_POLICY)
        self._session.add(record)
        self._session.flush()
        return record

    def get_prediction_run(self, prediction_id: str) -> PredictionRun | None:
        return self._session.get(PredictionRun, prediction_id)

    def list_prediction_runs(
        self,
        *,
        model_version_id: str | None = None,
        registered_model_id: str | None = None,
        prediction_mode: str | None = None,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[PredictionRun], int]:
        stmt = select(PredictionRun)
        count_stmt = select(func.count()).select_from(PredictionRun)
        if model_version_id:
            stmt = stmt.where(PredictionRun.model_version_id == model_version_id)
            count_stmt = count_stmt.where(PredictionRun.model_version_id == model_version_id)
        if registered_model_id:
            stmt = stmt.where(PredictionRun.registered_model_id == registered_model_id)
            count_stmt = count_stmt.where(PredictionRun.registered_model_id == registered_model_id)
        if prediction_mode:
            stmt = stmt.where(PredictionRun.prediction_mode == prediction_mode)
            count_stmt = count_stmt.where(PredictionRun.prediction_mode == prediction_mode)
        if status:
            stmt = stmt.where(PredictionRun.status == status)
            count_stmt = count_stmt.where(PredictionRun.status == status)

        total = int(self._session.scalar(count_stmt) or 0)
        rows = list(
            self._session.scalars(
                stmt.order_by(PredictionRun.created_at.desc(), PredictionRun.id.desc())
                .limit(min(max(limit, 1), 100))
                .offset(max(offset, 0))
            )
        )
        return rows, total

    def delete_prediction_run(
        self, prediction_id: str, *, storage: StorageService | None = None
    ) -> bool:
        rec = self._session.get(PredictionRun, prediction_id)
        if rec is None:
            return False
        if storage is not None:
            for key in (rec.input_storage_key, rec.result_storage_key):
                if key:
                    for cat in ("reports", "temporary"):
                        try:
                            storage.delete_file(cat, key)
                        except StorageError:
                            pass
        self._session.delete(rec)
        self._session.flush()
        return True

    @staticmethod
    def prediction_to_public_dict(
        rec: PredictionRun, *, storage: StorageService | None = None
    ) -> dict[str, Any]:
        """Serialize PredictionRun omitting all internal storage keys & OS paths."""
        result_available = bool(rec.result_storage_key)
        if result_available and storage is not None and rec.result_storage_key:
            result_available = storage.exists("reports", rec.result_storage_key)
        return {
            "id": rec.id,
            "model_version_id": rec.model_version_id,
            "registered_model_id": rec.registered_model_id,
            "registered_model_name": rec.registered_model_name,
            "model_version_number": rec.model_version_number,
            "artifact_id": rec.artifact_id,
            "artifact_source": rec.artifact_source,
            "artifact_checksum": rec.artifact_checksum,
            "experiment_id": rec.experiment_id,
            "problem_type": rec.problem_type,
            "target_column": rec.target_column,
            "prediction_mode": rec.prediction_mode,
            "failure_policy": rec.failure_policy,
            "status": rec.status,
            "background_job_id": rec.background_job_id,
            "original_filename": rec.original_filename,
            "input_row_count": rec.input_row_count,
            "valid_row_count": rec.valid_row_count,
            "successful_row_count": rec.successful_row_count,
            "failed_row_count": rec.failed_row_count,
            "retain_raw_inputs": bool(rec.retain_raw_inputs),
            "include_input_columns_in_export": bool(rec.include_input_columns_in_export),
            "result_available": result_available,
            "result_sha256": rec.result_sha256,
            "result_size_bytes": rec.result_size_bytes,
            "warnings_summary": json.loads(rec.warnings_summary_json or "[]"),
            "result_summary": json.loads(rec.result_summary_json or "{}"),
            "retention_policy": json.loads(rec.retention_policy_json or "{}"),
            "error_message": rec.error_message,
            "duration_seconds": rec.duration_seconds,
            "created_at": rec.created_at.isoformat(),
            "completed_at": rec.completed_at.isoformat() if rec.completed_at else None,
            "updated_at": rec.updated_at.isoformat(),
        }

    # --- Model Exports ---
    def create_model_export(self, record: ModelExport) -> ModelExport:
        self._session.add(record)
        self._session.flush()
        return record

    def get_model_export(self, export_id: str) -> ModelExport | None:
        return self._session.get(ModelExport, export_id)

    def list_model_exports(
        self,
        *,
        model_version_id: str | None = None,
        registered_model_id: str | None = None,
        export_format: str | None = None,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[ModelExport], int]:
        stmt = select(ModelExport)
        count_stmt = select(func.count()).select_from(ModelExport)
        if model_version_id:
            stmt = stmt.where(ModelExport.model_version_id == model_version_id)
            count_stmt = count_stmt.where(ModelExport.model_version_id == model_version_id)
        if registered_model_id:
            stmt = stmt.where(ModelExport.registered_model_id == registered_model_id)
            count_stmt = count_stmt.where(ModelExport.registered_model_id == registered_model_id)
        if export_format:
            stmt = stmt.where(ModelExport.export_format == export_format)
            count_stmt = count_stmt.where(ModelExport.export_format == export_format)
        if status:
            stmt = stmt.where(ModelExport.status == status)
            count_stmt = count_stmt.where(ModelExport.status == status)

        total = int(self._session.scalar(count_stmt) or 0)
        rows = list(
            self._session.scalars(
                stmt.order_by(ModelExport.created_at.desc(), ModelExport.id.desc())
                .limit(min(max(limit, 1), 100))
                .offset(max(offset, 0))
            )
        )
        return rows, total

    def delete_model_export(self, export_id: str, *, storage: StorageService | None = None) -> bool:
        rec = self._session.get(ModelExport, export_id)
        if rec is None:
            return False
        if storage is not None and rec.storage_key:
            try:
                storage.delete_file("reports", rec.storage_key)
            except StorageError:
                pass
        self._session.delete(rec)
        self._session.flush()
        return True

    def mark_export_status(
        self,
        export_id: str,
        *,
        status: str,
        error_message: str | None = None,
    ) -> None:
        rec = self._session.get(ModelExport, export_id)
        if rec is None:
            return
        rec.status = status
        rec.error_message = error_message
        if status in {"completed", "failed", "cancelled", "interrupted"}:
            rec.completed_at = utc_now()
        rec.updated_at = utc_now()
        self._session.flush()

    @staticmethod
    def export_to_public_dict(
        rec: ModelExport, *, storage: StorageService | None = None
    ) -> dict[str, Any]:
        """Serialize ModelExport strictly omitting internal storage_key & OS paths."""
        download_available = bool(rec.storage_key and rec.status == "completed")
        if download_available and storage is not None and rec.storage_key:
            download_available = storage.exists("reports", rec.storage_key)
        return {
            "id": rec.id,
            "model_version_id": rec.model_version_id,
            "registered_model_id": rec.registered_model_id,
            "registered_model_name": rec.registered_model_name,
            "model_version_number": rec.model_version_number,
            "artifact_id": rec.artifact_id,
            "artifact_source": rec.artifact_source,
            "artifact_checksum": rec.artifact_checksum,
            "export_format": rec.export_format,
            "status": rec.status,
            "background_job_id": rec.background_job_id,
            "export_config": json.loads(rec.export_config_json or "{}"),
            "manifest": json.loads(rec.manifest_json or "{}"),
            "parity_verification": json.loads(rec.parity_verification_json or "{}"),
            "download_available": download_available,
            "download_filename": rec.download_filename,
            "file_size_bytes": rec.file_size_bytes,
            "sha256_checksum": rec.sha256_checksum,
            "error_message": rec.error_message,
            "duration_seconds": rec.duration_seconds,
            "created_at": rec.created_at.isoformat(),
            "completed_at": rec.completed_at.isoformat() if rec.completed_at else None,
            "updated_at": rec.updated_at.isoformat(),
        }
