"""Create datasets metadata table.

Revision ID: 0001_create_datasets_table
Revises:
Create Date: 2026-12-30 06:00:00+00:00
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0001_create_datasets_table"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("storage_key", sa.String(length=64), nullable=False),
        sa.Column("file_format", sa.String(length=10), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256_checksum", sa.String(length=64), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("column_count", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_datasets")),
        sa.UniqueConstraint("storage_key", name=op.f("uq_datasets_storage_key")),
        sa.CheckConstraint(
            "file_format IN ('csv', 'xlsx')",
            name=op.f("ck_datasets_valid_file_format"),
        ),
        sa.CheckConstraint(
            "file_size_bytes > 0",
            name=op.f("ck_datasets_positive_file_size"),
        ),
        sa.CheckConstraint(
            "row_count IS NULL OR row_count >= 0",
            name=op.f("ck_datasets_non_negative_row_count"),
        ),
        sa.CheckConstraint(
            "column_count IS NULL OR column_count >= 0",
            name=op.f("ck_datasets_non_negative_column_count"),
        ),
        sa.CheckConstraint(
            "status IN ('uploading', 'ready', 'failed', 'deleting')",
            name=op.f("ck_datasets_valid_status"),
        ),
    )
    op.create_index(op.f("ix_datasets_storage_key"), "datasets", ["storage_key"], unique=True)
    op.create_index(op.f("ix_datasets_sha256_checksum"), "datasets", ["sha256_checksum"])
    op.create_index(op.f("ix_datasets_status"), "datasets", ["status"])
    op.create_index("ix_datasets_created_at_id", "datasets", ["created_at", "id"])


def downgrade() -> None:
    op.drop_index("ix_datasets_created_at_id", table_name="datasets")
    op.drop_index(op.f("ix_datasets_status"), table_name="datasets")
    op.drop_index(op.f("ix_datasets_sha256_checksum"), table_name="datasets")
    op.drop_index(op.f("ix_datasets_storage_key"), table_name="datasets")
    op.drop_table("datasets")
