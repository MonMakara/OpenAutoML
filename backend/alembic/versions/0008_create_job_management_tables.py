"""Create unified background job management tables.

Revision ID: 0008_create_job_management_tables
Revises: 0007_create_explainability_tables
Create Date: 2026-12-31
"""

from alembic import op
import sqlalchemy as sa

revision = "0008_create_job_management_tables"
down_revision = "0007_create_explainability_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "background_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("job_type", sa.String(length=32), nullable=False),
        sa.Column("display_name", sa.String(length=160), nullable=False),
        sa.Column("entity_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=True),
        sa.Column("experiment_id", sa.String(length=36), nullable=True),
        sa.Column("priority", sa.String(length=16), nullable=False),
        sa.Column("priority_weight", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("current_stage", sa.String(length=64), nullable=True),
        sa.Column("progress_current", sa.Integer(), nullable=True),
        sa.Column("progress_total", sa.Integer(), nullable=True),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("max_retries", sa.Integer(), nullable=False),
        sa.Column("worker_id", sa.String(length=64), nullable=True),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("process_start_ticks", sa.Integer(), nullable=True),
        sa.Column("ownership_token", sa.String(length=64), nullable=True),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("cancellation_reason", sa.Text(), nullable=True),
        sa.Column("blocked_reason", sa.Text(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("retry_reason", sa.Text(), nullable=True),
        sa.Column("resume_capability", sa.String(length=32), nullable=False),
        sa.Column("request_config_json", sa.Text(), nullable=False),
        sa.Column("resource_config_json", sa.Text(), nullable=False),
        sa.Column("execution_summary_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("queued_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "job_type IN ('training', 'optimization', 'evaluation', 'explainability', "
            "'refit', 'report_generation')",
            name=op.f("ck_background_jobs_ck_background_jobs_type"),
        ),
        sa.CheckConstraint(
            "priority IN ('low', 'normal', 'high')",
            name=op.f("ck_background_jobs_ck_background_jobs_priority"),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'queued', 'blocked', 'running', 'cancelling', "
            "'completed', 'partially_completed', 'failed', 'cancelled', 'interrupted', 'timed_out')",
            name=op.f("ck_background_jobs_ck_background_jobs_status"),
        ),
        sa.CheckConstraint(
            "attempt_number >= 0",
            name=op.f("ck_background_jobs_ck_background_jobs_attempt_nonneg"),
        ),
        sa.CheckConstraint(
            "max_retries >= 0",
            name=op.f("ck_background_jobs_ck_background_jobs_retries_nonneg"),
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_background_jobs_dataset_id_datasets"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_background_jobs_experiment_id_experiments"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_background_jobs")),
        sa.UniqueConstraint("idempotency_key", name=op.f("uq_background_jobs_idempotency_key")),
    )
    op.create_index(
        "ix_background_jobs_queue_order",
        "background_jobs",
        ["status", "priority_weight", "queued_at", "id"],
        unique=False,
    )
    op.create_index(
        "ix_background_jobs_type_status",
        "background_jobs",
        ["job_type", "status"],
        unique=False,
    )
    op.create_index(
        "ix_background_jobs_entity",
        "background_jobs",
        ["job_type", "entity_id"],
        unique=False,
    )
    op.create_index(
        "ix_background_jobs_created",
        "background_jobs",
        ["created_at", "id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_background_jobs_entity_id"), "background_jobs", ["entity_id"], unique=False
    )
    op.create_index(
        op.f("ix_background_jobs_dataset_id"), "background_jobs", ["dataset_id"], unique=False
    )
    op.create_index(
        op.f("ix_background_jobs_experiment_id"),
        "background_jobs",
        ["experiment_id"],
        unique=False,
    )

    op.create_table(
        "job_attempts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("worker_id", sa.String(length=64), nullable=True),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("process_start_ticks", sa.Integer(), nullable=True),
        sa.Column("ownership_token", sa.String(length=64), nullable=False),
        sa.Column("exit_code", sa.Integer(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("log_storage_key", sa.String(length=256), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "attempt_number >= 1", name=op.f("ck_job_attempts_ck_job_attempts_number_pos")
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'queued', 'blocked', 'running', 'cancelling', "
            "'completed', 'partially_completed', 'failed', 'cancelled', 'interrupted', 'timed_out')",
            name=op.f("ck_job_attempts_ck_job_attempts_status"),
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["background_jobs.id"],
            name=op.f("fk_job_attempts_job_id_background_jobs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_job_attempts")),
        sa.UniqueConstraint("job_id", "attempt_number", name="uq_job_attempts_job_num"),
    )
    op.create_index(op.f("ix_job_attempts_job_id"), "job_attempts", ["job_id"], unique=False)
    op.create_index(
        "ix_job_attempts_job_created", "job_attempts", ["job_id", "attempt_number"], unique=False
    )

    op.create_table(
        "job_dependencies",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("depends_on_job_id", sa.String(length=36), nullable=False),
        sa.Column("required_statuses_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["depends_on_job_id"],
            ["background_jobs.id"],
            name=op.f("fk_job_dependencies_depends_on_job_id_background_jobs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["background_jobs.id"],
            name=op.f("fk_job_dependencies_job_id_background_jobs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_job_dependencies")),
        sa.UniqueConstraint("job_id", "depends_on_job_id", name="uq_job_dependencies_edge"),
    )
    op.create_index(
        op.f("ix_job_dependencies_job_id"), "job_dependencies", ["job_id"], unique=False
    )
    op.create_index(
        "ix_job_dependencies_parent", "job_dependencies", ["depends_on_job_id"], unique=False
    )

    op.create_table(
        "job_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("attempt_id", sa.String(length=36), nullable=True),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("details_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "severity IN ('debug', 'info', 'warning', 'error')",
            name=op.f("ck_job_events_ck_job_events_severity"),
        ),
        sa.ForeignKeyConstraint(
            ["attempt_id"],
            ["job_attempts.id"],
            name=op.f("fk_job_events_attempt_id_job_attempts"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["background_jobs.id"],
            name=op.f("fk_job_events_job_id_background_jobs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_job_events")),
    )
    op.create_index(op.f("ix_job_events_job_id"), "job_events", ["job_id"], unique=False)
    op.create_index(
        "ix_job_events_job_created", "job_events", ["job_id", "created_at", "id"], unique=False
    )

    op.create_table(
        "scheduler_leases",
        sa.Column("lease_name", sa.String(length=64), nullable=False),
        sa.Column("scheduler_id", sa.String(length=64), nullable=False),
        sa.Column("host_pid", sa.Integer(), nullable=False),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("lease_name", name=op.f("pk_scheduler_leases")),
    )


def downgrade() -> None:
    op.drop_table("scheduler_leases")
    op.drop_index("ix_job_events_job_created", table_name="job_events")
    op.drop_index(op.f("ix_job_events_job_id"), table_name="job_events")
    op.drop_table("job_events")
    op.drop_index("ix_job_dependencies_parent", table_name="job_dependencies")
    op.drop_index(op.f("ix_job_dependencies_job_id"), table_name="job_dependencies")
    op.drop_table("job_dependencies")
    op.drop_index("ix_job_attempts_job_created", table_name="job_attempts")
    op.drop_index(op.f("ix_job_attempts_job_id"), table_name="job_attempts")
    op.drop_table("job_attempts")
    op.drop_index(op.f("ix_background_jobs_experiment_id"), table_name="background_jobs")
    op.drop_index(op.f("ix_background_jobs_dataset_id"), table_name="background_jobs")
    op.drop_index(op.f("ix_background_jobs_entity_id"), table_name="background_jobs")
    op.drop_index("ix_background_jobs_created", table_name="background_jobs")
    op.drop_index("ix_background_jobs_entity", table_name="background_jobs")
    op.drop_index("ix_background_jobs_type_status", table_name="background_jobs")
    op.drop_index("ix_background_jobs_queue_order", table_name="background_jobs")
    op.drop_table("background_jobs")
