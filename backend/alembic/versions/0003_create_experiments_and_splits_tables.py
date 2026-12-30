"""Create experiments, dataset_splits, and experiment_snapshots tables.

Revision ID: 0003_create_experiments_and_splits_tables
Revises: 0002_create_preprocessing_configurations_table
Create Date: 2026-12-30 08:30:00+00:00
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0003_create_experiments_and_splits_tables"
down_revision: str | Sequence[str] | None = "0002_create_preprocessing_configurations_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "experiments",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("preprocessing_config_id", sa.String(length=36), nullable=True),
        sa.Column("preprocessing_config_version", sa.Integer(), nullable=True),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("target_column", sa.String(length=256), nullable=False),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("schema_version", sa.String(length=16), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("latest_split_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_experiments")),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_experiments_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["preprocessing_config_id"],
            ["preprocessing_configurations.id"],
            name=op.f("fk_experiments_preprocessing_config_id_preprocessing_configurations"),
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "problem_type IN ('binary_classification', 'multiclass_classification', 'regression')",
            name=op.f("ck_experiments_valid_problem_type"),
        ),
        sa.CheckConstraint(
            "status IN ('draft', 'invalid', 'ready_for_training')",
            name=op.f("ck_experiments_valid_experiment_status"),
        ),
        sa.CheckConstraint("version >= 1", name=op.f("ck_experiments_positive_experiment_version")),
    )
    op.create_index(op.f("ix_experiments_dataset_id"), "experiments", ["dataset_id"])
    op.create_index(
        op.f("ix_experiments_preprocessing_config_id"),
        "experiments",
        ["preprocessing_config_id"],
    )
    op.create_index(op.f("ix_experiments_status"), "experiments", ["status"])
    op.create_index(
        "ix_experiments_dataset_updated", "experiments", ["dataset_id", "updated_at", "id"]
    )

    op.create_table(
        "dataset_splits",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("experiment_version", sa.Integer(), nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("strategy", sa.String(length=32), nullable=False),
        sa.Column("random_state", sa.Integer(), nullable=True),
        sa.Column("manifest_storage_key", sa.String(length=64), nullable=False),
        sa.Column("manifest_sha256", sa.String(length=64), nullable=False),
        sa.Column("train_count", sa.Integer(), nullable=False),
        sa.Column("validation_count", sa.Integer(), nullable=False),
        sa.Column("test_count", sa.Integer(), nullable=False),
        sa.Column("excluded_count", sa.Integer(), nullable=False),
        sa.Column("quality_summary_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dataset_splits")),
        sa.UniqueConstraint("manifest_storage_key", name=op.f("uq_dataset_splits_manifest_key")),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_dataset_splits_experiment_id_experiments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_dataset_splits_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("train_count >= 0", name=op.f("ck_dataset_splits_non_neg_train_count")),
        sa.CheckConstraint(
            "validation_count >= 0", name=op.f("ck_dataset_splits_non_neg_val_count")
        ),
        sa.CheckConstraint("test_count >= 0", name=op.f("ck_dataset_splits_non_neg_test_count")),
        sa.CheckConstraint(
            "excluded_count >= 0", name=op.f("ck_dataset_splits_non_neg_excluded_count")
        ),
    )
    op.create_index(op.f("ix_dataset_splits_experiment_id"), "dataset_splits", ["experiment_id"])
    op.create_index(op.f("ix_dataset_splits_dataset_id"), "dataset_splits", ["dataset_id"])
    op.create_index(
        "ix_dataset_splits_experiment_created",
        "dataset_splits",
        ["experiment_id", "created_at", "id"],
    )

    op.create_table(
        "experiment_snapshots",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("experiment_version", sa.Integer(), nullable=False),
        sa.Column("split_id", sa.String(length=36), nullable=True),
        sa.Column("snapshot_sha256", sa.String(length=64), nullable=False),
        sa.Column("snapshot_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_experiment_snapshots")),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
            name=op.f("fk_experiment_snapshots_experiment_id_experiments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_experiment_snapshots_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
    )
    op.create_index(
        op.f("ix_experiment_snapshots_experiment_id"), "experiment_snapshots", ["experiment_id"]
    )
    op.create_index(
        op.f("ix_experiment_snapshots_dataset_id"), "experiment_snapshots", ["dataset_id"]
    )
    op.create_index(
        "ix_experiment_snapshots_exp_created",
        "experiment_snapshots",
        ["experiment_id", "created_at", "id"],
    )


def downgrade() -> None:
    op.drop_index("ix_experiment_snapshots_exp_created", table_name="experiment_snapshots")
    op.drop_index(op.f("ix_experiment_snapshots_dataset_id"), table_name="experiment_snapshots")
    op.drop_index(op.f("ix_experiment_snapshots_experiment_id"), table_name="experiment_snapshots")
    op.drop_table("experiment_snapshots")

    op.drop_index("ix_dataset_splits_experiment_created", table_name="dataset_splits")
    op.drop_index(op.f("ix_dataset_splits_dataset_id"), table_name="dataset_splits")
    op.drop_index(op.f("ix_dataset_splits_experiment_id"), table_name="dataset_splits")
    op.drop_table("dataset_splits")

    op.drop_index("ix_experiments_dataset_updated", table_name="experiments")
    op.drop_index(op.f("ix_experiments_status"), table_name="experiments")
    op.drop_index(op.f("ix_experiments_preprocessing_config_id"), table_name="experiments")
    op.drop_index(op.f("ix_experiments_dataset_id"), table_name="experiments")
    op.drop_table("experiments")
