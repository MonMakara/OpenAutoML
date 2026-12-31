"""Create explainability_runs table.

Revision ID: 0007_create_explainability_tables
Revises: 0006_create_evaluation_tables
Create Date: 2026-12-31
"""

from alembic import op
import sqlalchemy as sa

revision = "0007_create_explainability_tables"
down_revision = "0006_create_evaluation_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "explainability_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("evaluation_id", sa.String(length=36), nullable=True),
        sa.Column("artifact_id", sa.String(length=36), nullable=False),
        sa.Column("artifact_source", sa.String(length=24), nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("model_display_name", sa.String(length=120), nullable=False),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("split_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("requested_methods_json", sa.Text(), nullable=False),
        sa.Column("available_sections_json", sa.Text(), nullable=False),
        sa.Column("data_selection_json", sa.Text(), nullable=False),
        sa.Column("parameters_json", sa.Text(), nullable=False),
        sa.Column("feature_lineage_json", sa.Text(), nullable=False),
        sa.Column("insights_json", sa.Text(), nullable=False),
        sa.Column("evaluation_context_json", sa.Text(), nullable=True),
        sa.Column("warnings_json", sa.Text(), nullable=False),
        sa.Column("dependency_versions_json", sa.Text(), nullable=False),
        sa.Column("results_storage_key", sa.String(length=256), nullable=True),
        sa.Column("results_sha256", sa.String(length=64), nullable=True),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'failed', 'cancelled', 'interrupted')",
            name=op.f("ck_explainability_runs_ck_explainability_runs_status"),
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_explainability_runs_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["evaluation_id"],
            ["model_evaluations.id"],
            name=op.f("fk_explainability_runs_evaluation_id_model_evaluations"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_explainability_runs_experiment_id_experiments"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_explainability_runs")),
    )
    op.create_index(
        op.f("ix_explainability_runs_artifact_id"),
        "explainability_runs",
        ["artifact_id"],
        unique=False,
    )
    op.create_index(
        "ix_explainability_runs_created",
        "explainability_runs",
        ["created_at", "id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_explainability_runs_dataset_id"),
        "explainability_runs",
        ["dataset_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_explainability_runs_evaluation_id"),
        "explainability_runs",
        ["evaluation_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_explainability_runs_experiment_id"),
        "explainability_runs",
        ["experiment_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_explainability_runs_experiment_id"), table_name="explainability_runs")
    op.drop_index(op.f("ix_explainability_runs_evaluation_id"), table_name="explainability_runs")
    op.drop_index(op.f("ix_explainability_runs_dataset_id"), table_name="explainability_runs")
    op.drop_index("ix_explainability_runs_created", table_name="explainability_runs")
    op.drop_index(op.f("ix_explainability_runs_artifact_id"), table_name="explainability_runs")
    op.drop_table("explainability_runs")
