"""Create Milestone 13 prediction_runs and model_exports tables.

Revision ID: 0010_create_inference_and_export_tables
Revises: 0009_create_lifecycle_and_registry_tables
Create Date: 2027-01-01 00:00:00.000000+00:00
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0010_create_inference_and_export_tables"
down_revision: str | None = "0009_create_lifecycle_and_registry_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "prediction_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("model_version_id", sa.String(length=36), nullable=True),
        sa.Column("registered_model_id", sa.String(length=36), nullable=True),
        sa.Column("registered_model_name", sa.String(length=140), nullable=True),
        sa.Column("model_version_number", sa.Integer(), nullable=True),
        sa.Column("artifact_id", sa.String(length=36), nullable=False),
        sa.Column("artifact_source", sa.String(length=24), nullable=False),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=True),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("target_column", sa.String(length=256), nullable=False),
        sa.Column("prediction_mode", sa.String(length=16), nullable=False),
        sa.Column("failure_policy", sa.String(length=16), nullable=False, server_default="partial"),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="pending"),
        sa.Column("background_job_id", sa.String(length=36), nullable=True),
        sa.Column("original_filename", sa.String(length=255), nullable=True),
        sa.Column("input_row_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("valid_row_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("successful_row_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_row_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("retain_raw_inputs", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "include_input_columns_in_export",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("input_storage_key", sa.String(length=128), nullable=True),
        sa.Column("result_storage_key", sa.String(length=128), nullable=True),
        sa.Column("result_sha256", sa.String(length=64), nullable=True),
        sa.Column("result_size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("column_mapping_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("warnings_summary_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("result_summary_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("retention_policy_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint("prediction_mode IN ('single', 'batch')", name="ck_pred_runs_mode"),
        sa.CheckConstraint("failure_policy IN ('strict', 'partial')", name="ck_pred_runs_policy"),
        sa.CheckConstraint(
            "status IN ('pending', 'queued', 'running', 'completed', "
            "'partially_completed', 'failed', 'cancelled', 'interrupted')",
            name="ck_pred_runs_status",
        ),
        sa.CheckConstraint("input_row_count >= 0", name="ck_pred_runs_input_rows"),
        sa.CheckConstraint("successful_row_count >= 0", name="ck_pred_runs_success_rows"),
        sa.CheckConstraint("failed_row_count >= 0", name="ck_pred_runs_failed_rows"),
    )
    op.create_index("ix_prediction_runs_model_version_id", "prediction_runs", ["model_version_id"])
    op.create_index(
        "ix_prediction_runs_registered_model_id", "prediction_runs", ["registered_model_id"]
    )
    op.create_index("ix_prediction_runs_artifact_id", "prediction_runs", ["artifact_id"])
    op.create_index("ix_prediction_runs_experiment_id", "prediction_runs", ["experiment_id"])
    op.create_index(
        "ix_prediction_runs_background_job_id", "prediction_runs", ["background_job_id"]
    )
    op.create_index(
        "ix_prediction_runs_model_created",
        "prediction_runs",
        ["model_version_id", "created_at", "id"],
    )
    op.create_index(
        "ix_prediction_runs_mode_status",
        "prediction_runs",
        ["prediction_mode", "status", "created_at"],
    )

    op.create_table(
        "model_exports",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("model_version_id", sa.String(length=36), nullable=True),
        sa.Column("registered_model_id", sa.String(length=36), nullable=True),
        sa.Column("registered_model_name", sa.String(length=140), nullable=True),
        sa.Column("model_version_number", sa.Integer(), nullable=True),
        sa.Column("artifact_id", sa.String(length=36), nullable=False),
        sa.Column("artifact_source", sa.String(length=24), nullable=False),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=False),
        sa.Column("export_format", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="pending"),
        sa.Column("background_job_id", sa.String(length=36), nullable=True),
        sa.Column("export_config_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("manifest_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("parity_verification_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("storage_key", sa.String(length=128), nullable=True),
        sa.Column("download_filename", sa.String(length=255), nullable=True),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("sha256_checksum", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "export_format IN ('openautoml_package', 'python_pipeline', 'onnx', 'metadata_only')",
            name="ck_model_exports_format",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'queued', 'running', 'completed', "
            "'failed', 'cancelled', 'interrupted')",
            name="ck_model_exports_status",
        ),
    )
    op.create_index("ix_model_exports_model_version_id", "model_exports", ["model_version_id"])
    op.create_index(
        "ix_model_exports_registered_model_id", "model_exports", ["registered_model_id"]
    )
    op.create_index("ix_model_exports_artifact_id", "model_exports", ["artifact_id"])
    op.create_index("ix_model_exports_background_job_id", "model_exports", ["background_job_id"])
    op.create_index(
        "ix_model_exports_version_created",
        "model_exports",
        ["model_version_id", "created_at", "id"],
    )


def downgrade() -> None:
    op.drop_table("model_exports")
    op.drop_table("prediction_runs")
