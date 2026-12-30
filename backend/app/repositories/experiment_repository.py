"""Repository for persisted ML experiments, dataset split records, and immutable snapshots."""

from dataclasses import dataclass

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.ml_engine.experiments.common import ExperimentStatus
from app.models.dataset import utc_now
from app.models.experiment import DatasetSplit, Experiment, ExperimentSnapshot

DEFAULT_EXPERIMENT_LIST_LIMIT = 20
MAX_EXPERIMENT_LIST_LIMIT = 100


@dataclass(frozen=True)
class ExperimentCreateParams:
    dataset_id: str
    dataset_checksum: str
    preprocessing_config_id: str | None
    preprocessing_config_version: int | None
    name: str
    description: str
    target_column: str
    problem_type: str
    status: str
    schema_version: str
    config_json: str


@dataclass(frozen=True)
class ExperimentUpdateParams:
    name: str | None = None
    description: str | None = None
    target_column: str | None = None
    problem_type: str | None = None
    status: str | None = None
    preprocessing_config_id: str | None = None
    preprocessing_config_version: int | None = None
    update_preprocessing_ref: bool = False
    config_json: str | None = None
    dataset_checksum: str | None = None


@dataclass(frozen=True)
class SplitRecordCreateParams:
    split_id: str
    experiment_id: str
    dataset_id: str
    dataset_checksum: str
    experiment_version: int
    mode: str
    strategy: str
    random_state: int | None
    manifest_storage_key: str
    manifest_sha256: str
    train_count: int
    validation_count: int
    test_count: int
    excluded_count: int
    quality_summary_json: str


@dataclass(frozen=True)
class SnapshotCreateParams:
    experiment_id: str
    dataset_id: str
    dataset_checksum: str
    experiment_version: int
    split_id: str | None
    snapshot_sha256: str
    snapshot_json: str


class SQLAlchemyExperimentRepository:
    """SQLAlchemy 2.x repository for experiments, splits, and snapshots (service owns commits)."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, params: ExperimentCreateParams) -> Experiment:
        rec = Experiment(
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            preprocessing_config_id=params.preprocessing_config_id,
            preprocessing_config_version=params.preprocessing_config_version,
            name=params.name,
            description=params.description,
            target_column=params.target_column,
            problem_type=params.problem_type,
            status=params.status,
            schema_version=params.schema_version,
            version=1,
            config_json=params.config_json,
        )
        self._session.add(rec)
        self._session.flush()
        return rec

    def get_by_id(self, experiment_id: str) -> Experiment | None:
        return self._session.get(Experiment, experiment_id)

    def list_experiments(
        self,
        *,
        dataset_id: str | None = None,
        limit: int = DEFAULT_EXPERIMENT_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[Experiment], int]:
        bounded_limit = max(1, min(limit, MAX_EXPERIMENT_LIST_LIMIT))
        bounded_offset = max(0, offset)

        count_stmt = select(func.count()).select_from(Experiment)
        query_stmt = select(Experiment)
        if dataset_id is not None:
            count_stmt = count_stmt.where(Experiment.dataset_id == dataset_id)
            query_stmt = query_stmt.where(Experiment.dataset_id == dataset_id)

        total = int(self._session.scalar(count_stmt) or 0)
        items = list(
            self._session.scalars(
                query_stmt.order_by(desc(Experiment.updated_at), desc(Experiment.id))
                .limit(bounded_limit)
                .offset(bounded_offset)
            ).all()
        )
        return items, total

    def update(self, experiment_id: str, params: ExperimentUpdateParams) -> Experiment | None:
        rec = self.get_by_id(experiment_id)
        if rec is None:
            return None
        if params.name is not None:
            rec.name = params.name
        if params.description is not None:
            rec.description = params.description
        if params.target_column is not None:
            rec.target_column = params.target_column
        if params.problem_type is not None:
            rec.problem_type = params.problem_type
        if params.status is not None:
            rec.status = params.status
        if params.update_preprocessing_ref:
            rec.preprocessing_config_id = params.preprocessing_config_id
            rec.preprocessing_config_version = params.preprocessing_config_version
        if params.config_json is not None:
            rec.config_json = params.config_json
        if params.dataset_checksum is not None:
            rec.dataset_checksum = params.dataset_checksum

        rec.version += 1
        rec.updated_at = utc_now()
        self._session.flush()
        return rec

    def set_status(self, experiment_id: str, status: str) -> Experiment | None:
        rec = self.get_by_id(experiment_id)
        if rec is None:
            return None
        rec.status = status
        rec.updated_at = utc_now()
        self._session.flush()
        return rec

    def duplicate(self, experiment_id: str, *, new_name: str | None = None) -> Experiment | None:
        src = self.get_by_id(experiment_id)
        if src is None:
            return None
        clone_name = (new_name or f"{src.name} (Copy)")[:120]
        return self.create(
            ExperimentCreateParams(
                dataset_id=src.dataset_id,
                dataset_checksum=src.dataset_checksum,
                preprocessing_config_id=src.preprocessing_config_id,
                preprocessing_config_version=src.preprocessing_config_version,
                name=clone_name,
                description=src.description,
                target_column=src.target_column,
                problem_type=src.problem_type,
                status=ExperimentStatus.DRAFT.value,
                schema_version=src.schema_version,
                config_json=src.config_json,
            )
        )

    def delete(self, experiment_id: str) -> tuple[bool, list[str]]:
        """Delete an experiment (cascading splits/snapshots) and return manifest keys to unlink."""
        rec = self.get_by_id(experiment_id)
        if rec is None:
            return False, []
        splits = self.list_splits(experiment_id)
        manifest_keys = [s.manifest_storage_key for s in splits]
        self._session.delete(rec)
        self._session.flush()
        return True, manifest_keys

    def create_split(self, params: SplitRecordCreateParams) -> DatasetSplit:
        rec = DatasetSplit(
            id=params.split_id,
            experiment_id=params.experiment_id,
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            experiment_version=params.experiment_version,
            mode=params.mode,
            strategy=params.strategy,
            random_state=params.random_state,
            manifest_storage_key=params.manifest_storage_key,
            manifest_sha256=params.manifest_sha256,
            train_count=params.train_count,
            validation_count=params.validation_count,
            test_count=params.test_count,
            excluded_count=params.excluded_count,
            quality_summary_json=params.quality_summary_json,
        )
        self._session.add(rec)
        exp = self.get_by_id(params.experiment_id)
        if exp is not None:
            exp.latest_split_id = rec.id
            exp.updated_at = utc_now()
        self._session.flush()
        return rec

    def get_split_by_id(self, split_id: str) -> DatasetSplit | None:
        return self._session.get(DatasetSplit, split_id)

    def get_latest_split(self, experiment_id: str) -> DatasetSplit | None:
        stmt = (
            select(DatasetSplit)
            .where(DatasetSplit.experiment_id == experiment_id)
            .order_by(desc(DatasetSplit.created_at), desc(DatasetSplit.id))
            .limit(1)
        )
        return self._session.scalar(stmt)

    def list_splits(self, experiment_id: str) -> list[DatasetSplit]:
        stmt = (
            select(DatasetSplit)
            .where(DatasetSplit.experiment_id == experiment_id)
            .order_by(desc(DatasetSplit.created_at), desc(DatasetSplit.id))
        )
        return list(self._session.scalars(stmt).all())

    def create_snapshot(self, params: SnapshotCreateParams) -> ExperimentSnapshot:
        rec = ExperimentSnapshot(
            experiment_id=params.experiment_id,
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            experiment_version=params.experiment_version,
            split_id=params.split_id,
            snapshot_sha256=params.snapshot_sha256,
            snapshot_json=params.snapshot_json,
        )
        self._session.add(rec)
        self._session.flush()
        return rec

    def list_snapshots(self, experiment_id: str) -> list[ExperimentSnapshot]:
        stmt = (
            select(ExperimentSnapshot)
            .where(ExperimentSnapshot.experiment_id == experiment_id)
            .order_by(desc(ExperimentSnapshot.created_at), desc(ExperimentSnapshot.id))
        )
        return list(self._session.scalars(stmt).all())
