"""Create optimization_runs, optimization_trials, and optimization_artifacts tables.

Revision ID: 0005_create_optimization_tables
Revises: 0004_create_training_tables
Create Date: 2026-12-30 23:30:00+00:00
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0005_create_optimization_tables"
down_revision: str | Sequence[str] | None = "0004_create_training_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "optimization_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("snapshot_id", sa.String(length=36), nullable=True),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("split_id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("profile", sa.String(length=32), nullable=False),
        sa.Column("method", sa.String(length=32), nullable=False),
        sa.Column("primary_metric", sa.String(length=64), nullable=False),
        sa.Column("direction", sa.String(length=16), nullable=False),
        sa.Column("evaluation_source", sa.String(length=32), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("current_stage", sa.String(length=32), nullable=False),
        sa.Column("current_model_id", sa.String(length=64), nullable=True),
        sa.Column("current_trial_number", sa.Integer(), nullable=False),
        sa.Column("current_fold", sa.Integer(), nullable=False),
        sa.Column("total_folds", sa.Integer(), nullable=False),
        sa.Column("max_trials", sa.Integer(), nullable=False),
        sa.Column("completed_trials", sa.Integer(), nullable=False),
        sa.Column("failed_trials", sa.Integer(), nullable=False),
        sa.Column("pruned_trials", sa.Integer(), nullable=False),
        sa.Column("best_trial_id", sa.String(length=36), nullable=True),
        sa.Column("best_score", sa.Float(), nullable=True),
        sa.Column("selected_trial_id", sa.String(length=36), nullable=True),
        sa.Column("resumed_count", sa.Integer(), nullable=False),
        sa.Column("resume_note", sa.Text(), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("run_config_json", sa.Text(), nullable=False),
        sa.Column("snapshot_json", sa.Text(), nullable=False),
        sa.Column("ranking_json", sa.Text(), nullable=True),
        sa.Column("work_estimate_json", sa.Text(), nullable=True),
        sa.Column("warnings_json", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_optimization_runs")),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_optimization_runs_experiment_id_experiments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["snapshot_id"],
            ["experiment_snapshots.id"],
            name=op.f("fk_optimization_runs_snapshot_id_experiment_snapshots"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_optimization_runs_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'partially_completed', 'failed', 'cancelled', 'interrupted')",
            name=op.f("ck_optimization_runs_valid_optimization_run_status"),
        ),
    )
    op.create_index(
        "ix_opt_runs_experiment_created", "optimization_runs", ["experiment_id", "created_at", "id"]
    )
    op.create_index(
        "ix_opt_runs_dataset_created", "optimization_runs", ["dataset_id", "created_at", "id"]
    )
    op.create_index(
        op.f("ix_optimization_runs_experiment_id"), "optimization_runs", ["experiment_id"]
    )
    op.create_index(op.f("ix_optimization_runs_dataset_id"), "optimization_runs", ["dataset_id"])
    op.create_index(
        op.f("ix_optimization_runs_problem_type"), "optimization_runs", ["problem_type"]
    )
    op.create_index(op.f("ix_optimization_runs_method"), "optimization_runs", ["method"])
    op.create_index(op.f("ix_optimization_runs_status"), "optimization_runs", ["status"])

    op.create_table(
        "optimization_trials",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("optimization_run_id", sa.String(length=36), nullable=False),
        sa.Column("trial_number", sa.Integer(), nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("is_baseline", sa.Boolean(), nullable=False),
        sa.Column("is_default_reference", sa.Boolean(), nullable=False),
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
        sa.Column("early_stopping_json", sa.Text(), nullable=True),
        sa.Column("pruning_reason", sa.Text(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("fit_duration_seconds", sa.Float(), nullable=False),
        sa.Column("validation_duration_seconds", sa.Float(), nullable=False),
        sa.Column("total_duration_seconds", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_optimization_trials")),
        sa.ForeignKeyConstraint(
            ["optimization_run_id"],
            ["optimization_runs.id"],
            name=op.f("fk_optimization_trials_optimization_run_id_optimization_runs"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'pruned', 'cancelled', 'interrupted')",
            name=op.f("ck_optimization_trials_valid_optimization_trial_status"),
        ),
    )
    op.create_index(
        "ix_opt_trials_run_number", "optimization_trials", ["optimization_run_id", "trial_number"]
    )
    op.create_index(
        op.f("ix_optimization_trials_optimization_run_id"),
        "optimization_trials",
        ["optimization_run_id"],
    )
    op.create_index(op.f("ix_optimization_trials_model_id"), "optimization_trials", ["model_id"])
    op.create_index(op.f("ix_optimization_trials_status"), "optimization_trials", ["status"])

    op.create_table(
        "optimization_artifacts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("optimization_run_id", sa.String(length=36), nullable=False),
        sa.Column("trial_id", sa.String(length=36), nullable=False),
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
        sa.PrimaryKeyConstraint("id", name=op.f("pk_optimization_artifacts")),
        sa.UniqueConstraint("storage_key", name=op.f("uq_optimization_artifacts_storage_key")),
        sa.ForeignKeyConstraint(
            ["optimization_run_id"],
            ["optimization_runs.id"],
            name=op.f("fk_optimization_artifacts_optimization_run_id_optimization_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["trial_id"],
            ["optimization_trials.id"],
            name=op.f("fk_optimization_artifacts_trial_id_optimization_trials"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_optimization_artifacts_experiment_id_experiments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_optimization_artifacts_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "size_bytes > 0", name=op.f("ck_optimization_artifacts_positive_opt_artifact_size")
        ),
    )
    op.create_index(
        "ix_opt_artifacts_run_created",
        "optimization_artifacts",
        ["optimization_run_id", "created_at"],
    )
    op.create_index(
        op.f("ix_optimization_artifacts_optimization_run_id"),
        "optimization_artifacts",
        ["optimization_run_id"],
    )
    op.create_index(
        op.f("ix_optimization_artifacts_trial_id"), "optimization_artifacts", ["trial_id"]
    )


def downgrade() -> None:
    op.drop_table("optimization_artifacts")
    op.drop_table("optimization_trials")
    op.drop_table("optimization_runs")
