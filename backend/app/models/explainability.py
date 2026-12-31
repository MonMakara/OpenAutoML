"""SQLAlchemy ORM model for persistent Explainable AI (XAI) runs (Milestone 10 / AML-100)."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import Boolean, CheckConstraint, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.dataset import UTCDateTime, utc_now


class ExplainabilityRun(Base):
    """Persisted XAI run metadata with large section payloads stored in LocalStorageService."""

    __tablename__ = "explainability_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'failed', 'cancelled', 'interrupted')",
            name="ck_explainability_runs_status",
        ),
        Index("ix_explainability_runs_created", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    experiment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evaluation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("model_evaluations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    artifact_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    artifact_source: Mapped[str] = mapped_column(String(24), nullable=False, default="training")
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False)
    split_id: Mapped[str] = mapped_column(String(36), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")

    requested_methods_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    available_sections_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    data_selection_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    parameters_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    feature_lineage_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    insights_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    evaluation_context_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    dependency_versions_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    results_storage_key: Mapped[str | None] = mapped_column(String(256), nullable=True)
    results_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )
