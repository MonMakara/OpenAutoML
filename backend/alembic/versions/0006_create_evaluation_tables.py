"""Create model_evaluations table.

Revision ID: 0006_create_evaluation_tables
Revises: 0005_create_optimization_tables
Create Date: 2026-12-31 07:30:00+00:00
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0006_create_evaluation_tables"
down_revision: str | Sequence[str] | None = "0005_create_optimization_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "model_evaluations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("snapshot_id", sa.String(length=36), nullable=True),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("split_id", sa.String(length=36), nullable=False),
        sa.Column("training_run_id", sa.String(length=36), nullable=True),
        sa.Column("optimization_run_id", sa.String(length=36), nullable=True),
        sa.Column("candidate_or_trial_id", sa.String(length=36), nullable=True),
        sa.Column("artifact_id", sa.String(length=36), nullable=True),
        sa.Column("artifact_source", sa.String(length=24), nullable=True),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("name", sa.String(length=140), nullable=False),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("evaluation_source", sa.String(length=32), nullable=False),
        sa.Column("primary_metric", sa.String(length=64), nullable=False),
        sa.Column("primary_metric_value", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("is_immutable", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("idempotency_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("evaluation_config_version", sa.String(length=16), nullable=False),
        sa.Column("n_observations", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("unique_observations", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("evaluation_config_json", sa.Text(), nullable=False),
        sa.Column("threshold_config_json", sa.Text(), nullable=True),
        sa.Column("calibration_config_json", sa.Text(), nullable=True),
        sa.Column("metrics_summary_json", sa.Text(), nullable=True),
        sa.Column("diagnostics_summary_json", sa.Text(), nullable=True),
        sa.Column("diagnostics_storage_key", sa.String(length=256), nullable=True),
        sa.Column("insights_json", sa.Text(), nullable=True),
        sa.Column("test_reuse_json", sa.Text(), nullable=True),
        sa.Column("software_versions_json", sa.Text(), nullable=True),
        sa.Column("warnings_json", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "evaluation_source IN ('training_diagnostics', 'cross_validation', "
            "'out_of_fold', 'validation_partition', 'held_out_test')",
            name="ck_model_evaluations_source",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'failed', 'cancelled', 'interrupted')",
            name="ck_model_evaluations_status",
        ),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["snapshot_id"], ["experiment_snapshots.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["training_run_id"], ["training_runs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(
            ["optimization_run_id"], ["optimization_runs.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_model_evaluations_experiment_id", "model_evaluations", ["experiment_id"])
    op.create_index("ix_model_evaluations_dataset_id", "model_evaluations", ["dataset_id"])
    op.create_index("ix_model_evaluations_split_id", "model_evaluations", ["split_id"])
    op.create_index("ix_model_evaluations_artifact_id", "model_evaluations", ["artifact_id"])
    op.create_index(
        "ix_model_evaluations_idempotency_fingerprint",
        "model_evaluations",
        ["idempotency_fingerprint"],
    )
    op.create_index(
        "ix_model_evaluations_dataset_split_source",
        "model_evaluations",
        ["dataset_id", "split_id", "evaluation_source"],
    )
    op.create_index("ix_model_evaluations_created", "model_evaluations", ["created_at", "id"])


def downgrade() -> None:
    op.drop_index("ix_model_evaluations_created", table_name="model_evaluations")
    op.drop_index("ix_model_evaluations_dataset_split_source", table_name="model_evaluations")
    op.drop_index("ix_model_evaluations_idempotency_fingerprint", table_name="model_evaluations")
    op.drop_index("ix_model_evaluations_artifact_id", table_name="model_evaluations")
    op.drop_index("ix_model_evaluations_split_id", table_name="model_evaluations")
    op.drop_index("ix_model_evaluations_dataset_id", table_name="model_evaluations")
    op.drop_index("ix_model_evaluations_experiment_id", table_name="model_evaluations")
    op.drop_table("model_evaluations")
