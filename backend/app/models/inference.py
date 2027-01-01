"""SQLAlchemy ORM models for privacy-aware prediction history and model exports (Step 12 / AML-130)."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.dataset import UTCDateTime, utc_now

_PREDICTION_STATUSES_SQL = (
    "status IN ('pending', 'queued', 'running', 'completed', "
    "'partially_completed', 'failed', 'cancelled', 'interrupted')"
)
_EXPORT_FORMATS_SQL = (
    "export_format IN ('openautoml_package', 'python_pipeline', 'onnx', 'metadata_only')"
)
_EXPORT_STATUSES_SQL = (
    "status IN ('pending', 'queued', 'running', 'completed', 'failed', 'cancelled', 'interrupted')"
)


class PredictionRun(Base):
    """Privacy-aware persisted record for single or batch local model predictions."""

    __tablename__ = "prediction_runs"
    __table_args__ = (
        CheckConstraint("prediction_mode IN ('single', 'batch')", name="ck_pred_runs_mode"),
        CheckConstraint("failure_policy IN ('strict', 'partial')", name="ck_pred_runs_policy"),
        CheckConstraint(_PREDICTION_STATUSES_SQL, name="ck_pred_runs_status"),
        CheckConstraint("input_row_count >= 0", name="ck_pred_runs_input_rows"),
        CheckConstraint("successful_row_count >= 0", name="ck_pred_runs_success_rows"),
        CheckConstraint("failed_row_count >= 0", name="ck_pred_runs_failed_rows"),
        Index("ix_prediction_runs_model_created", "model_version_id", "created_at", "id"),
        Index("ix_prediction_runs_mode_status", "prediction_mode", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    model_version_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    registered_model_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    registered_model_name: Mapped[str | None] = mapped_column(String(140), nullable=True)
    model_version_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    artifact_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    artifact_source: Mapped[str] = mapped_column(String(24), nullable=False)
    artifact_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False)
    target_column: Mapped[str] = mapped_column(String(256), nullable=False)
    prediction_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    failure_policy: Mapped[str] = mapped_column(String(16), nullable=False, default="partial")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    background_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)

    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    input_row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    valid_row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    successful_row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Privacy-by-default: raw single prediction inputs are NEVER retained unless explicitly opted in
    retain_raw_inputs: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    include_input_columns_in_export: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    input_storage_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    result_storage_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    result_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    result_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    column_mapping_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    warnings_summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    result_summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    retention_policy_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class ModelExport(Base):
    """Persisted record for a portable model package, Python pipeline, ONNX, or metadata export."""

    __tablename__ = "model_exports"
    __table_args__ = (
        CheckConstraint(_EXPORT_FORMATS_SQL, name="ck_model_exports_format"),
        CheckConstraint(_EXPORT_STATUSES_SQL, name="ck_model_exports_status"),
        Index("ix_model_exports_version_created", "model_version_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    model_version_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    registered_model_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    registered_model_name: Mapped[str | None] = mapped_column(String(140), nullable=True)
    model_version_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    artifact_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    artifact_source: Mapped[str] = mapped_column(String(24), nullable=False)
    artifact_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    export_format: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    background_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)

    export_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    manifest_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    parity_verification_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    storage_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    download_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    sha256_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )
