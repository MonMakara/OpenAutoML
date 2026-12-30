"""Create preprocessing_configurations metadata table.

Revision ID: 0002_create_preprocessing_configurations_table
Revises: 0001_create_datasets_table
Create Date: 2026-12-30 07:30:00+00:00
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0002_create_preprocessing_configurations_table"
down_revision: str | Sequence[str] | None = "0001_create_datasets_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "preprocessing_configurations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("schema_version", sa.String(length=16), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("target_column", sa.String(length=256), nullable=True),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_preprocessing_configurations")),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_preprocessing_configurations_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "version >= 1",
            name=op.f("ck_preprocessing_configurations_positive_version"),
        ),
    )
    op.create_index(
        op.f("ix_preprocessing_configurations_dataset_id"),
        "preprocessing_configurations",
        ["dataset_id"],
    )
    op.create_index(
        "ix_preprocessing_configurations_dataset_updated",
        "preprocessing_configurations",
        ["dataset_id", "updated_at", "id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_preprocessing_configurations_dataset_updated",
        table_name="preprocessing_configurations",
    )
    op.drop_index(
        op.f("ix_preprocessing_configurations_dataset_id"),
        table_name="preprocessing_configurations",
    )
    op.drop_table("preprocessing_configurations")
