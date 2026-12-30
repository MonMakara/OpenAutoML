"""Migration and repository tests for preprocessing configuration persistence."""

from pathlib import Path
from uuid import uuid4

from alembic import command

from app.core.database import DatabaseManager
from app.core.migrations import get_alembic_config, upgrade_to_head
from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import DatasetCreateParams, SQLAlchemyDatasetRepository
from app.repositories.preprocessing_repository import (
    PreprocessingConfigCreateParams,
    PreprocessingConfigUpdateParams,
    SQLAlchemyPreprocessingConfigRepository,
)


def test_migration_0002_upgrade_downgrade_and_cascade_delete(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'prep_persist.db'}"
    upgrade_to_head(database_url=db_url)

    # Verify clean downgrade back to 0001 and re-upgrade to head.
    alembic_cfg = get_alembic_config(database_url=db_url)
    command.downgrade(alembic_cfg, "0001_create_datasets_table")
    command.upgrade(alembic_cfg, "head")

    db = DatabaseManager(db_url)
    try:
        with db.session_scope() as session:
            ds_repo = SQLAlchemyDatasetRepository(session)
            ds = ds_repo.create(
                DatasetCreateParams(
                    display_name="Housing",
                    original_filename="housing.csv",
                    storage_key=f"{uuid4().hex}.csv",
                    file_format=DatasetFormat.CSV,
                    file_size_bytes=512,
                    sha256_checksum="a" * 64,
                    status=DatasetStatus.READY,
                )
            )
            ds_id = ds.id

            prep_repo = SQLAlchemyPreprocessingConfigRepository(session)
            created = prep_repo.create(
                PreprocessingConfigCreateParams(
                    dataset_id=ds_id,
                    dataset_checksum=ds.sha256_checksum,
                    name="Starter Prep",
                    description="Initial config",
                    schema_version="1.0",
                    target_column="price",
                    config_json='{"schema_version":"1.0","name":"Starter Prep","steps":[]}',
                )
            )
            cfg_id = created.id
            assert created.version == 1

            updated = prep_repo.update(
                cfg_id,
                PreprocessingConfigUpdateParams(name="Starter Prep v2"),
            )
            assert updated is not None
            assert updated.version == 2
            assert updated.name == "Starter Prep v2"

            cloned = prep_repo.duplicate(cfg_id)
            assert cloned is not None
            assert cloned.id != cfg_id
            assert cloned.version == 1
            assert cloned.name.endswith("(Copy)")

            items, total = prep_repo.list_by_dataset(ds_id)
            assert total == 2
            assert len(items) == 2

            # Deleting parent dataset cascades and deletes dependent preprocessing configs.
            assert ds_repo.delete(ds_id) is True

        with db.session_scope() as session:
            prep_repo = SQLAlchemyPreprocessingConfigRepository(session)
            assert prep_repo.get_by_id(cfg_id) is None
            items, total = prep_repo.list_by_dataset(ds_id)
            assert total == 0
    finally:
        db.dispose()
