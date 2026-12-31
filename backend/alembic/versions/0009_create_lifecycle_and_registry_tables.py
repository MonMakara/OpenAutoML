"""Create Milestone 12 experiment lifecycle, versioning, model registry & reproducibility tables.

Revision ID: 0009_create_lifecycle_and_registry_tables
Revises: 0008_create_job_management_tables
Create Date: 2026-12-31
"""

from alembic import op
import sqlalchemy as sa

revision = "0009_create_lifecycle_and_registry_tables"
down_revision = "0008_create_job_management_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("experiments") as batch_op:
        batch_op.add_column(sa.Column("dataset_version_id", sa.String(length=36), nullable=True))
        batch_op.add_column(
            sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.text("0"))
        )
        batch_op.add_column(sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(
            sa.Column("is_pinned", sa.Boolean(), nullable=False, server_default=sa.text("0"))
        )
        batch_op.add_column(
            sa.Column("notes", sa.Text(), nullable=False, server_default=sa.text("''"))
        )
        batch_op.create_index("ix_experiments_dataset_version_id", ["dataset_version_id"])
        batch_op.create_index("ix_experiments_is_archived", ["is_archived"])
        batch_op.create_index("ix_experiments_is_pinned", ["is_pinned"])

    op.create_table(
        "dataset_versions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("file_format", sa.String(length=10), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("storage_key", sa.String(length=64), nullable=False),
        sa.Column("sha256_checksum", sa.String(length=64), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("column_count", sa.Integer(), nullable=True),
        sa.Column("schema_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("schema_json", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("version_number >= 1", name="ck_dataset_versions_positive_ver"),
        sa.CheckConstraint("file_format IN ('csv', 'xlsx')", name="ck_dataset_versions_format"),
        sa.CheckConstraint("file_size_bytes > 0", name="ck_dataset_versions_size"),
        sa.CheckConstraint(
            "status IN ('active', 'archived', 'missing')", name="ck_dataset_versions_status"
        ),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("dataset_id", "version_number", name="uq_dataset_versions_dataset_ver"),
        sa.UniqueConstraint("storage_key"),
    )
    op.create_index("ix_dataset_versions_dataset_id", "dataset_versions", ["dataset_id"])
    op.create_index("ix_dataset_versions_storage_key", "dataset_versions", ["storage_key"])
    op.create_index("ix_dataset_versions_sha256_checksum", "dataset_versions", ["sha256_checksum"])
    op.create_index(
        "ix_dataset_versions_dataset_created",
        "dataset_versions",
        ["dataset_id", "created_at", "id"],
    )

    op.create_table(
        "configuration_versions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("config_type", sa.String(length=32), nullable=False),
        sa.Column("entity_id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=True),
        sa.Column("dataset_id", sa.String(length=36), nullable=True),
        sa.Column("dataset_version_id", sa.String(length=36), nullable=True),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("parent_version_id", sa.String(length=36), nullable=True),
        sa.Column("config_checksum", sa.String(length=64), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("snapshot_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("version_number >= 1", name="ck_config_versions_positive_ver"),
        sa.CheckConstraint(
            "config_type IN ('preprocessing', 'experiment', 'training', "
            "'optimization', 'evaluation', 'explainability')",
            name="ck_config_versions_type",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "config_type", "entity_id", "version_number", name="uq_config_versions_entity_ver"
        ),
    )
    op.create_index(
        "ix_configuration_versions_config_type", "configuration_versions", ["config_type"]
    )
    op.create_index("ix_configuration_versions_entity_id", "configuration_versions", ["entity_id"])
    op.create_index(
        "ix_configuration_versions_experiment_id", "configuration_versions", ["experiment_id"]
    )
    op.create_index(
        "ix_configuration_versions_dataset_id", "configuration_versions", ["dataset_id"]
    )
    op.create_index(
        "ix_configuration_versions_config_checksum", "configuration_versions", ["config_checksum"]
    )
    op.create_index(
        "ix_config_versions_experiment_created",
        "configuration_versions",
        ["experiment_id", "created_at", "id"],
    )

    op.create_table(
        "registered_models",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=140), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("target_column", sa.String(length=256), nullable=False),
        sa.Column("input_schema_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("preferred_version_id", sa.String(length=36), nullable=True),
        sa.Column("is_archived", sa.Boolean(), nullable=False),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "problem_type IN ('binary_classification', 'multiclass_classification', 'regression')",
            name="ck_registered_models_problem_type",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_index("ix_registered_models_name", "registered_models", ["name"])
    op.create_index("ix_registered_models_problem_type", "registered_models", ["problem_type"])
    op.create_index("ix_registered_models_is_archived", "registered_models", ["is_archived"])
    op.create_index("ix_registered_models_updated", "registered_models", ["updated_at", "id"])

    op.create_table(
        "model_versions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("registered_model_id", sa.String(length=36), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("artifact_id", sa.String(length=36), nullable=False),
        sa.Column("artifact_source", sa.String(length=24), nullable=False),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("model_display_name", sa.String(length=120), nullable=False),
        sa.Column("problem_type", sa.String(length=32), nullable=False),
        sa.Column("target_column", sa.String(length=256), nullable=False),
        sa.Column("input_features_json", sa.Text(), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=True),
        sa.Column("dataset_version_id", sa.String(length=36), nullable=True),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=True),
        sa.Column("experiment_id", sa.String(length=36), nullable=True),
        sa.Column("snapshot_id", sa.String(length=36), nullable=True),
        sa.Column("split_id", sa.String(length=36), nullable=True),
        sa.Column("training_run_id", sa.String(length=36), nullable=True),
        sa.Column("optimization_run_id", sa.String(length=36), nullable=True),
        sa.Column("candidate_or_trial_id", sa.String(length=36), nullable=True),
        sa.Column("environment_snapshot_id", sa.String(length=36), nullable=True),
        sa.Column("hyperparameters_json", sa.Text(), nullable=False),
        sa.Column("evaluation_refs_json", sa.Text(), nullable=False),
        sa.Column("explainability_refs_json", sa.Text(), nullable=False),
        sa.Column("lifecycle_state", sa.String(length=24), nullable=False),
        sa.Column("intended_use", sa.Text(), nullable=False),
        sa.Column("user_limitations", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("version_number >= 1", name="ck_model_versions_positive_ver"),
        sa.CheckConstraint(
            "artifact_source IN ('training', 'optimization')",
            name="ck_model_versions_artifact_source",
        ),
        sa.CheckConstraint(
            "lifecycle_state IN ('candidate', 'validated', 'preferred', 'archived')",
            name="ck_model_versions_lifecycle_state",
        ),
        sa.ForeignKeyConstraint(
            ["registered_model_id"], ["registered_models.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "registered_model_id", "version_number", name="uq_model_versions_reg_ver"
        ),
    )
    op.create_index(
        "ix_model_versions_registered_model_id", "model_versions", ["registered_model_id"]
    )
    op.create_index("ix_model_versions_artifact_id", "model_versions", ["artifact_id"])
    op.create_index("ix_model_versions_dataset_id", "model_versions", ["dataset_id"])
    op.create_index("ix_model_versions_experiment_id", "model_versions", ["experiment_id"])
    op.create_index("ix_model_versions_lifecycle_state", "model_versions", ["lifecycle_state"])
    op.create_index(
        "ix_model_versions_reg_created",
        "model_versions",
        ["registered_model_id", "created_at", "id"],
    )

    op.create_table(
        "model_lifecycle_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("registered_model_id", sa.String(length=36), nullable=False),
        sa.Column("model_version_id", sa.String(length=36), nullable=False),
        sa.Column("from_state", sa.String(length=24), nullable=True),
        sa.Column("to_state", sa.String(length=24), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("evidence_evaluation_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "to_state IN ('candidate', 'validated', 'preferred', 'archived')",
            name="ck_model_lifecycle_to_state",
        ),
        sa.ForeignKeyConstraint(
            ["registered_model_id"], ["registered_models.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_model_lifecycle_events_registered_model_id",
        "model_lifecycle_events",
        ["registered_model_id"],
    )
    op.create_index(
        "ix_model_lifecycle_events_model_version_id",
        "model_lifecycle_events",
        ["model_version_id"],
    )
    op.create_index(
        "ix_model_lifecycle_version_created",
        "model_lifecycle_events",
        ["model_version_id", "created_at", "id"],
    )

    op.create_table(
        "environment_snapshots",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("entity_type", sa.String(length=32), nullable=False),
        sa.Column("entity_id", sa.String(length=36), nullable=False),
        sa.Column("app_version", sa.String(length=32), nullable=False),
        sa.Column("git_commit", sa.String(length=64), nullable=True),
        sa.Column("git_dirty", sa.Boolean(), nullable=True),
        sa.Column("python_version", sa.String(length=32), nullable=False),
        sa.Column("os_name", sa.String(length=64), nullable=False),
        sa.Column("cpu_architecture", sa.String(length=32), nullable=False),
        sa.Column("packages_json", sa.Text(), nullable=False),
        sa.Column("random_state", sa.Integer(), nullable=True),
        sa.Column("execution_config_json", sa.Text(), nullable=False),
        sa.Column("snapshot_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_environment_snapshots_entity_type", "environment_snapshots", ["entity_type"]
    )
    op.create_index("ix_environment_snapshots_entity_id", "environment_snapshots", ["entity_id"])
    op.create_index(
        "ix_environment_snapshots_snapshot_sha256", "environment_snapshots", ["snapshot_sha256"]
    )
    op.create_index(
        "ix_env_snapshots_entity",
        "environment_snapshots",
        ["entity_type", "entity_id", "created_at"],
    )

    op.create_table(
        "reproduction_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("reference_run_type", sa.String(length=24), nullable=False),
        sa.Column("reference_run_id", sa.String(length=36), nullable=False),
        sa.Column("reference_experiment_id", sa.String(length=36), nullable=False),
        sa.Column("mode", sa.String(length=36), nullable=False),
        sa.Column("reproduced_run_id", sa.String(length=36), nullable=True),
        sa.Column("background_job_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("verification_status", sa.String(length=36), nullable=False),
        sa.Column("manifest_sha256", sa.String(length=64), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("preflight_json", sa.Text(), nullable=False),
        sa.Column("comparison_json", sa.Text(), nullable=True),
        sa.Column("environment_snapshot_id", sa.String(length=36), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "reference_run_type IN ('training', 'optimization')", name="ck_repro_ref_type"
        ),
        sa.CheckConstraint(
            "mode IN ('reproduce_configuration', 'reproduce_split', "
            "'reproduce_selected_model', 'reproduce_optimization_search')",
            name="ck_repro_mode",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'blocked')",
            name="ck_repro_status",
        ),
        sa.CheckConstraint(
            "verification_status IN ('pending', 'configuration_reproduced', "
            "'numerically_consistent', 'different_numerical_results', "
            "'environment_mismatch', 'incompatible_dependencies', "
            "'missing_source_data', 'unable_to_verify')",
            name="ck_repro_verification_status",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_reproduction_runs_reference_run_id", "reproduction_runs", ["reference_run_id"]
    )
    op.create_index(
        "ix_reproduction_runs_reference_experiment_id",
        "reproduction_runs",
        ["reference_experiment_id"],
    )
    op.create_index(
        "ix_reproduction_runs_reproduced_run_id", "reproduction_runs", ["reproduced_run_id"]
    )
    op.create_index(
        "ix_reproduction_runs_background_job_id", "reproduction_runs", ["background_job_id"]
    )
    op.create_index("ix_reproduction_runs_status", "reproduction_runs", ["status"])
    op.create_index(
        "ix_reproduction_runs_verification_status", "reproduction_runs", ["verification_status"]
    )
    op.create_index(
        "ix_repro_runs_ref_created", "reproduction_runs", ["reference_run_id", "created_at", "id"]
    )

    op.create_table(
        "entity_tags",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("entity_type", sa.String(length=32), nullable=False),
        sa.Column("entity_id", sa.String(length=36), nullable=False),
        sa.Column("tag", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "entity_type IN ('experiment', 'registered_model', 'training_run', 'optimization_run')",
            name="ck_entity_tags_type",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("entity_type", "entity_id", "tag", name="uq_entity_tags_unique"),
    )
    op.create_index("ix_entity_tags_entity_type", "entity_tags", ["entity_type"])
    op.create_index("ix_entity_tags_entity_id", "entity_tags", ["entity_id"])
    op.create_index("ix_entity_tags_tag", "entity_tags", ["tag"])
    op.create_index("ix_entity_tags_lookup", "entity_tags", ["entity_type", "tag"])

    op.create_table(
        "entity_notes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("entity_type", sa.String(length=32), nullable=False),
        sa.Column("entity_id", sa.String(length=36), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=140), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "entity_type IN ('experiment', 'registered_model', 'training_run', 'optimization_run')",
            name="ck_entity_notes_type",
        ),
        sa.CheckConstraint(
            "category IN ('rationale', 'preprocessing', 'model_config', "
            "'observation', 'limitation', 'general')",
            name="ck_entity_notes_category",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_entity_notes_entity_type", "entity_notes", ["entity_type"])
    op.create_index("ix_entity_notes_entity_id", "entity_notes", ["entity_id"])
    op.create_index(
        "ix_entity_notes_entity_updated",
        "entity_notes",
        ["entity_type", "entity_id", "updated_at"],
    )

    op.create_table(
        "experiment_activity_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("actor_type", sa.String(length=16), nullable=False),
        sa.Column("related_entity_type", sa.String(length=48), nullable=True),
        sa.Column("related_entity_id", sa.String(length=64), nullable=True),
        sa.Column("summary", sa.String(length=500), nullable=False),
        sa.Column("details_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("actor_type IN ('user', 'system')", name="ck_exp_activity_actor"),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_experiment_activity_events_experiment_id",
        "experiment_activity_events",
        ["experiment_id"],
    )
    op.create_index(
        "ix_experiment_activity_events_event_type", "experiment_activity_events", ["event_type"]
    )
    op.create_index(
        "ix_exp_activity_exp_created",
        "experiment_activity_events",
        ["experiment_id", "created_at", "id"],
    )


def downgrade() -> None:
    op.drop_table("experiment_activity_events")
    op.drop_table("entity_notes")
    op.drop_table("entity_tags")
    op.drop_table("reproduction_runs")
    op.drop_table("environment_snapshots")
    op.drop_table("model_lifecycle_events")
    op.drop_table("model_versions")
    op.drop_table("registered_models")
    op.drop_table("configuration_versions")
    op.drop_table("dataset_versions")

    with op.batch_alter_table("experiments") as batch_op:
        batch_op.drop_index("ix_experiments_is_pinned")
        batch_op.drop_index("ix_experiments_is_archived")
        batch_op.drop_index("ix_experiments_dataset_version_id")
        batch_op.drop_column("notes")
        batch_op.drop_column("is_pinned")
        batch_op.drop_column("archived_at")
        batch_op.drop_column("is_archived")
        batch_op.drop_column("dataset_version_id")
