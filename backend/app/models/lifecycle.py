"""SQLAlchemy ORM models for Milestone 12 experiment lifecycle, versioning, registry & reproducibility."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.dataset import UTCDateTime, utc_now


class DatasetVersion(Base):
    """Immutable version record belonging to a logical Dataset."""

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version_number", name="uq_dataset_versions_dataset_ver"),
        CheckConstraint("version_number >= 1", name="ck_dataset_versions_positive_ver"),
        CheckConstraint("file_format IN ('csv', 'xlsx')", name="ck_dataset_versions_format"),
        CheckConstraint("file_size_bytes > 0", name="ck_dataset_versions_size"),
        CheckConstraint(
            "status IN ('active', 'archived', 'missing')", name="ck_dataset_versions_status"
        ),
        Index("ix_dataset_versions_dataset_created", "dataset_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    dataset_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    file_format: Mapped[str] = mapped_column(String(10), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    sha256_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    row_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    column_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    schema_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    schema_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)


class ConfigurationVersion(Base):
    """Immutable versioned configuration snapshot across preprocessing, experiments, and runs."""

    __tablename__ = "configuration_versions"
    __table_args__ = (
        UniqueConstraint(
            "config_type", "entity_id", "version_number", name="uq_config_versions_entity_ver"
        ),
        CheckConstraint("version_number >= 1", name="ck_config_versions_positive_ver"),
        CheckConstraint(
            "config_type IN ('preprocessing', 'experiment', 'training', "
            "'optimization', 'evaluation', 'explainability')",
            name="ck_config_versions_type",
        ),
        Index("ix_config_versions_experiment_created", "experiment_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    config_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    experiment_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    dataset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    dataset_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    config_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)


class RegisteredModel(Base):
    """Logical named model grouping compatible immutable ModelVersion artifacts."""

    __tablename__ = "registered_models"
    __table_args__ = (
        CheckConstraint(
            "problem_type IN ('binary_classification', 'multiclass_classification', 'regression')",
            name="ck_registered_models_problem_type",
        ),
        Index("ix_registered_models_updated", "updated_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(140), nullable=False, unique=True, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    target_column: Mapped[str] = mapped_column(String(256), nullable=False)
    input_schema_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    preferred_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    is_archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    archived_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class ModelVersion(Base):
    """Immutable registry version referencing an existing trusted fitted model artifact."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("registered_model_id", "version_number", name="uq_model_versions_reg_ver"),
        CheckConstraint("version_number >= 1", name="ck_model_versions_positive_ver"),
        CheckConstraint(
            "artifact_source IN ('training', 'optimization')",
            name="ck_model_versions_artifact_source",
        ),
        CheckConstraint(
            "lifecycle_state IN ('candidate', 'validated', 'preferred', 'archived')",
            name="ck_model_versions_lifecycle_state",
        ),
        Index("ix_model_versions_reg_created", "registered_model_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    registered_model_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    artifact_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    artifact_source: Mapped[str] = mapped_column(String(24), nullable=False)
    artifact_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False)
    target_column: Mapped[str] = mapped_column(String(256), nullable=False)
    input_features_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    dataset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    dataset_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    dataset_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    experiment_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    snapshot_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    split_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    training_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    optimization_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    candidate_or_trial_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    environment_snapshot_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    hyperparameters_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    evaluation_refs_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    explainability_refs_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    lifecycle_state: Mapped[str] = mapped_column(
        String(24), nullable=False, default="candidate", index=True
    )
    intended_use: Mapped[str] = mapped_column(Text, nullable=False, default="")
    user_limitations: Mapped[str] = mapped_column(Text, nullable=False, default="")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class ModelLifecycleEvent(Base):
    """Audit log of explicit model lifecycle state changes (never implies deployment approval)."""

    __tablename__ = "model_lifecycle_events"
    __table_args__ = (
        CheckConstraint(
            "to_state IN ('candidate', 'validated', 'preferred', 'archived')",
            name="ck_model_lifecycle_to_state",
        ),
        Index("ix_model_lifecycle_version_created", "model_version_id", "created_at", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    registered_model_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_version_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("model_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    from_state: Mapped[str | None] = mapped_column(String(24), nullable=True)
    to_state: Mapped[str] = mapped_column(String(24), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence_evaluation_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)


class EnvironmentSnapshot(Base):
    """Genuine runtime execution environment snapshot (zero secrets or private absolute paths)."""

    __tablename__ = "environment_snapshots"
    __table_args__ = (Index("ix_env_snapshots_entity", "entity_type", "entity_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    app_version: Mapped[str] = mapped_column(String(32), nullable=False)
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    git_dirty: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    python_version: Mapped[str] = mapped_column(String(32), nullable=False)
    os_name: Mapped[str] = mapped_column(String(64), nullable=False)
    cpu_architecture: Mapped[str] = mapped_column(String(32), nullable=False)
    packages_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    random_state: Mapped[int | None] = mapped_column(Integer, nullable=True)
    execution_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    snapshot_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)


class ReproductionRun(Base):
    """Controlled experiment reproduction record linked to its immutable reference run."""

    __tablename__ = "reproduction_runs"
    __table_args__ = (
        CheckConstraint(
            "reference_run_type IN ('training', 'optimization')",
            name="ck_repro_ref_type",
        ),
        CheckConstraint(
            "mode IN ('reproduce_configuration', 'reproduce_split', "
            "'reproduce_selected_model', 'reproduce_optimization_search')",
            name="ck_repro_mode",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'blocked')",
            name="ck_repro_status",
        ),
        CheckConstraint(
            "verification_status IN ('pending', 'configuration_reproduced', "
            "'numerically_consistent', 'different_numerical_results', "
            "'environment_mismatch', 'incompatible_dependencies', "
            "'missing_source_data', 'unable_to_verify')",
            name="ck_repro_verification_status",
        ),
        Index("ix_repro_runs_ref_created", "reference_run_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    reference_run_type: Mapped[str] = mapped_column(String(24), nullable=False)
    reference_run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    reference_experiment_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(36), nullable=False)
    reproduced_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    background_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending", index=True)
    verification_status: Mapped[str] = mapped_column(
        String(36), nullable=False, default="pending", index=True
    )
    manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_json: Mapped[str] = mapped_column(Text, nullable=False)
    preflight_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    comparison_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    environment_snapshot_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class EntityTag(Base):
    """Lightweight normalized tags across experiments, registered models, and runs."""

    __tablename__ = "entity_tags"
    __table_args__ = (
        UniqueConstraint("entity_type", "entity_id", "tag", name="uq_entity_tags_unique"),
        CheckConstraint(
            "entity_type IN ('experiment', 'registered_model', 'training_run', 'optimization_run')",
            name="ck_entity_tags_type",
        ),
        Index("ix_entity_tags_lookup", "entity_type", "tag"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    tag: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)


class EntityNote(Base):
    """Structured plain-text/Markdown notes (sanitized; never raw HTML) attached to ML entities."""

    __tablename__ = "entity_notes"
    __table_args__ = (
        CheckConstraint(
            "entity_type IN ('experiment', 'registered_model', 'training_run', 'optimization_run')",
            name="ck_entity_notes_type",
        ),
        CheckConstraint(
            "category IN ('rationale', 'preprocessing', 'model_config', "
            "'observation', 'limitation', 'general')",
            name="ck_entity_notes_category",
        ),
        Index("ix_entity_notes_entity_updated", "entity_type", "entity_id", "updated_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False, default="general")
    title: Mapped[str] = mapped_column(String(140), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class ExperimentActivityEvent(Base):
    """User-facing experiment lifecycle timeline events (complements worker job_events)."""

    __tablename__ = "experiment_activity_events"
    __table_args__ = (
        CheckConstraint("actor_type IN ('user', 'system')", name="ck_exp_activity_actor"),
        Index("ix_exp_activity_exp_created", "experiment_id", "created_at", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_type: Mapped[str] = mapped_column(String(16), nullable=False, default="user")
    related_entity_type: Mapped[str | None] = mapped_column(String(48), nullable=True)
    related_entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary: Mapped[str] = mapped_column(String(500), nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
