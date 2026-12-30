"""Create training_runs, training_candidates, and training_artifacts tables.

Revision ID: 0004_create_training_tables
Revises: 0003_create_experiments_and_splits_tables
Create Date: 2026-12-30 18:36:00+00:00
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0004_create_training_tables"
down_revision: str | Sequence[str] | None = "0003_create_experiments_and_splits_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "training_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("snapshot_id", sa.String(length=36), nullable=True),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("split_id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("profile", sa.String(length=32), nullable=False),
        sa.Column("primary_metric", sa.String(length=64), nullable=False),
        sa.Column("evaluation_source", sa.String(length=32), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("current_stage", sa.String(length=32), nullable=False),
        sa.Column("current_model_id", sa.String(length=64), nullable=True),
        sa.Column("current_model_label", sa.String(length=120), nullable=True),
        sa.Column("current_fold", sa.Integer(), nullable=False),
        sa.Column("total_folds", sa.Integer(), nullable=False),
        sa.Column("total_candidates", sa.Integer(), nullable=False),
        sa.Column("completed_candidates", sa.Integer(), nullable=False),
        sa.Column("failed_candidates", sa.Integer(), nullable=False),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("run_config_json", sa.Text(), nullable=False),
        sa.Column("snapshot_json", sa.Text(), nullable=False),
        sa.Column("comparison_json", sa.Text(), nullable=True),
        sa.Column("warnings_json", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("selected_candidate_id", sa.String(length=36), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_training_runs")),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_training_runs_experiment_id_experiments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["snapshot_id"],
            ["experiment_snapshots.id"],
            name=op.f("fk_training_runs_snapshot_id_experiment_snapshots"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_training_runs_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'partially_completed', 'failed', 'cancelled', 'interrupted')",
            name=op.f("ck_training_runs_valid_training_run_status"),
        ),
    )
    op.create_index(op.f("ix_training_runs_experiment_id"), "training_runs", ["experiment_id"])
    op.create_index(op.f("ix_training_runs_dataset_id"), "training_runs", ["dataset_id"])
    op.create_index(op.f("ix_training_runs_status"), "training_runs", ["status"])
    op.create_index(
        "ix_training_runs_experiment_created",
        "training_runs",
        ["experiment_id", "created_at", "id"],
    )
    op.create_index(
        "ix_training_runs_dataset_created",
        "training_runs",
        ["dataset_id", "created_at", "id"],
    )

    op.create_table(
        "training_candidates",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("training_run_id", sa.String(length=36), nullable=False),
        sa.Column("execution_order", sa.Integer(), nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("label", sa.String(length=120), nullable=False),
        sa.Column("is_baseline", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("evaluation_source", sa.String(length=32), nullable=True),
        sa.Column("primary_metric_name", sa.String(length=64), nullable=False),
        sa.Column("primary_metric_value", sa.Float(), nullable=True),
        sa.Column("primary_metric_std", sa.Float(), nullable=True),
        sa.Column("rank", sa.Integer(), nullable=True),
        sa.Column("eligible_for_ranking", sa.Boolean(), nullable=False),
        sa.Column("ineligibility_reason", sa.Text(), nullable=True),
        sa.Column("total_folds", sa.Integer(), nullable=False),
        sa.Column("successful_folds", sa.Integer(), nullable=False),
        sa.Column("failed_folds", sa.Integer(), nullable=False),
        sa.Column("hyperparameters_json", sa.Text(), nullable=False),
        sa.Column("effective_hyperparameters_json", sa.Text(), nullable=True),
        sa.Column("metrics_json", sa.Text(), nullable=True),
        sa.Column("fold_results_json", sa.Text(), nullable=True),
        sa.Column("applied_adjustments_json", sa.Text(), nullable=False),
        sa.Column("warnings_json", sa.Text(), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("fit_duration_seconds", sa.Float(), nullable=False),
        sa.Column("validation_duration_seconds", sa.Float(), nullable=False),
        sa.Column("total_duration_seconds", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_training_candidates")),
        sa.ForeignKeyConstraint(
            ["training_run_id"],
            ["training_runs.id"],
            name=op.f("fk_training_candidates_training_run_id_training_runs"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled', 'skipped')",
            name=op.f("ck_training_candidates_valid_candidate_status"),
        ),
    )
    op.create_index(
        op.f("ix_training_candidates_training_run_id"),
        "training_candidates",
        ["training_run_id"],
    )
    op.create_index(
        "ix_training_candidates_run_order",
        "training_candidates",
        ["training_run_id", "execution_order"],
    )

    op.create_table(
        "training_artifacts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("training_run_id", sa.String(length=36), nullable=False),
        sa.Column("candidate_id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("split_id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("storage_key", sa.String(length=64), nullable=False),
        sa.Column("sha256_checksum", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("refit_partitions_json", sa.Text(), nullable=False),
        sa.Column("refit_row_count", sa.Integer(), nullable=False),
        sa.Column("held_out_test_row_count", sa.Integer(), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_training_artifacts")),
        sa.UniqueConstraint("storage_key", name=op.f("uq_training_artifacts_storage_key")),
        sa.ForeignKeyConstraint(
            ["training_run_id"],
            ["training_runs.id"],
            name=op.f("fk_training_artifacts_training_run_id_training_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["candidate_id"],
            ["training_candidates.id"],
            name=op.f("fk_training_artifacts_candidate_id_training_candidates"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_training_artifacts_experiment_id_experiments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_training_artifacts_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "size_bytes > 0", name=op.f("ck_training_artifacts_positive_artifact_size")
        ),
    )
    op.create_index(
        op.f("ix_training_artifacts_training_run_id"),
        "training_artifacts",
        ["training_run_id"],
    )
    op.create_index(
        op.f("ix_training_artifacts_candidate_id"),
        "training_artifacts",
        ["candidate_id"],
    )
    op.create_index(
        "ix_training_artifacts_run_created",
        "training_artifacts",
        ["training_run_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_training_artifacts_run_created", table_name="training_artifacts")
    op.drop_index(op.f("ix_training_artifacts_candidate_id"), table_name="training_artifacts")
    op.drop_index(op.f("ix_training_artifacts_training_run_id"), table_name="training_artifacts")
    op.drop_table("training_artifacts")

    op.drop_index("ix_training_candidates_run_order", table_name="training_candidates")
    op.drop_index(op.f("ix_training_candidates_training_run_id"), table_name="training_candidates")
    op.drop_table("training_candidates")

    op.drop_index("ix_training_runs_dataset_created", table_name="training_runs")
    op.drop_index("ix_training_runs_experiment_created", table_name="training_runs")
    op.drop_index(op.f("ix_training_runs_status"), table_name="training_runs")
    op.drop_index(op.f("ix_training_runs_dataset_id"), table_name="training_runs")
    op.drop_index(op.f("ix_training_runs_experiment_id"), table_name="training_runs")
    op.drop_table("training_runs")
