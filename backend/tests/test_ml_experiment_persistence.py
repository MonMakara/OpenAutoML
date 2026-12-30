"""Migration and repository tests for ML experiment, split, and snapshot persistence."""

from pathlib import Path
from uuid import uuid4

from alembic import command

from app.core.database import DatabaseManager
from app.core.migrations import get_alembic_config, upgrade_to_head
from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import DatasetCreateParams, SQLAlchemyDatasetRepository
from app.repositories.experiment_repository import (
    ExperimentCreateParams,
    ExperimentUpdateParams,
    SnapshotCreateParams,
    SplitRecordCreateParams,
    SQLAlchemyExperimentRepository,
)
from app.repositories.preprocessing_repository import (
    PreprocessingConfigCreateParams,
    SQLAlchemyPreprocessingConfigRepository,
)


def test_migration_0003_and_experiment_deletion_preserves_dataset_and_preprocessing(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'exp_persist.db'}"
    upgrade_to_head(database_url=db_url)

    # Verify clean downgrade to 0002 and re-upgrade to head (0003).
    alembic_cfg = get_alembic_config(database_url=db_url)
    command.downgrade(alembic_cfg, "0002_create_preprocessing_configurations_table")
    command.upgrade(alembic_cfg, "head")

    db = DatabaseManager(db_url)
    try:
        with db.session_scope() as session:
            ds_repo = SQLAlchemyDatasetRepository(session)
            ds = ds_repo.create(
                DatasetCreateParams(
                    display_name="Churn",
                    original_filename="churn.csv",
                    storage_key=f"{uuid4().hex}.csv",
                    file_format=DatasetFormat.CSV,
                    file_size_bytes=512,
                    sha256_checksum="a" * 64,
                    status=DatasetStatus.READY,
                )
            )
            prep_repo = SQLAlchemyPreprocessingConfigRepository(session)
            prep = prep_repo.create(
                PreprocessingConfigCreateParams(
                    dataset_id=ds.id,
                    dataset_checksum=ds.sha256_checksum,
                    name="Prep v1",
                    description="",
                    schema_version="1.0",
                    target_column="churn",
                    config_json='{"schema_version":"1.0","name":"Prep v1","steps":[]}',
                )
            )

            exp_repo = SQLAlchemyExperimentRepository(session)
            exp = exp_repo.create(
                ExperimentCreateParams(
                    dataset_id=ds.id,
                    dataset_checksum=ds.sha256_checksum,
                    preprocessing_config_id=prep.id,
                    preprocessing_config_version=prep.version,
                    name="Churn Baseline",
                    description="Initial draft",
                    target_column="churn",
                    problem_type="binary_classification",
                    status="draft",
                    schema_version="1.0",
                    config_json="{}",
                )
            )
            assert exp.version == 1

            updated = exp_repo.update(exp.id, ExperimentUpdateParams(name="Churn Baseline v2"))
            assert updated is not None and updated.version == 2

            split = exp_repo.create_split(
                SplitRecordCreateParams(
                    split_id=str(uuid4()),
                    experiment_id=exp.id,
                    dataset_id=ds.id,
                    dataset_checksum=ds.sha256_checksum,
                    experiment_version=updated.version,
                    mode="train_test",
                    strategy="stratified",
                    random_state=42,
                    manifest_storage_key=f"{uuid4().hex}.json",
                    manifest_sha256="c" * 64,
                    train_count=80,
                    validation_count=0,
                    test_count=20,
                    excluded_count=0,
                    quality_summary_json="{}",
                )
            )
            assert exp_repo.get_latest_split(exp.id) is not None

            snap = exp_repo.create_snapshot(
                SnapshotCreateParams(
                    experiment_id=exp.id,
                    dataset_id=ds.id,
                    dataset_checksum=ds.sha256_checksum,
                    experiment_version=updated.version,
                    split_id=split.id,
                    snapshot_sha256="d" * 64,
                    snapshot_json="{}",
                )
            )
            assert len(exp_repo.list_snapshots(exp.id)) == 1
            assert snap.split_id == split.id

            # Duplicate creates independent v1 draft.
            clone = exp_repo.duplicate(exp.id)
            assert clone is not None and clone.version == 1 and clone.status == "draft"

            # Deleting original experiment cascades splits/snapshots, NOT dataset or preprocessing!
            deleted, keys = exp_repo.delete(exp.id)
            assert deleted is True
            assert keys == [split.manifest_storage_key]
            assert ds_repo.get_by_id(ds.id) is not None
            assert prep_repo.get_by_id(prep.id) is not None
    finally:
        db.dispose()
