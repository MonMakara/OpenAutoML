"""Application service orchestrating ML experiments, splits, snapshots, and readiness."""

from collections import OrderedDict
import copy
import json
from typing import Any
from uuid import UUID

from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.ml_engine.experiments.common import (
    EXPERIMENT_SCHEMA_VERSION,
    ExperimentError,
    ExperimentStatus,
)
from app.ml_engine.experiments.config import ExperimentConfig, build_immutable_snapshot
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.experiment_validation import validate_experiment_readiness
from app.ml_engine.experiments.feature_validation import validate_feature_selection
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset
from app.ml_engine.experiments.problem_detection import recommend_problem_type
from app.ml_engine.experiments.split_quality import analyze_split_quality
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.models.experiment import DatasetSplit, Experiment, ExperimentSnapshot
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.experiment_repository import (
    ExperimentCreateParams,
    ExperimentUpdateParams,
    SnapshotCreateParams,
    SplitRecordCreateParams,
    SQLAlchemyExperimentRepository,
)
from app.repositories.preprocessing_repository import SQLAlchemyPreprocessingConfigRepository
from app.schemas.common import PaginationMeta
from app.schemas.experiment import (
    DatasetSplitResponse,
    ExperimentDeleteResponse,
    ExperimentListResponse,
    ExperimentRecordResponse,
    ExperimentSnapshotResponse,
    ExperimentUpdateRequest,
)
from app.services.dataset_access import DatasetAccessService, validate_dataset_id
from app.services.exceptions import DatasetValidationError, ServiceError
from app.services.split_manifest_store import SplitManifestStore


class ExperimentNotFoundError(ServiceError):
    def __init__(self, message: str = "Experiment not found.") -> None:
        super().__init__(message, code="EXPERIMENT_NOT_FOUND", status_code=404)


class SplitNotFoundError(ServiceError):
    def __init__(
        self, message: str = "No dataset split has been generated for this experiment yet."
    ) -> None:
        super().__init__(message, code="SPLIT_NOT_FOUND", status_code=404)


_PROBLEM_REC_CACHE_MAX = 64
_problem_rec_cache: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()


def _validate_experiment_id(experiment_id: str) -> str:
    try:
        return str(UUID(str(experiment_id).strip()))
    except (ValueError, AttributeError) as exc:
        raise DatasetValidationError("Invalid experiment identifier format.") from exc


def _to_experiment_response(
    rec: Experiment,
    *,
    dataset_display_name: str | None,
    current_dataset_checksum: str | None,
) -> ExperimentRecordResponse:
    parsed = ExperimentConfig.model_validate_json(rec.config_json)
    parsed = parsed.model_copy(
        update={
            "dataset_id": rec.dataset_id,
            "dataset_checksum": rec.dataset_checksum,
            "name": rec.name,
            "description": rec.description,
            "version": rec.version,
            "created_at": rec.created_at.isoformat(),
            "updated_at": rec.updated_at.isoformat(),
        }
    )
    return ExperimentRecordResponse(
        id=rec.id,
        dataset_id=rec.dataset_id,
        dataset_display_name=dataset_display_name,
        dataset_checksum=rec.dataset_checksum,
        checksum_matches_dataset=(
            current_dataset_checksum is not None
            and rec.dataset_checksum == current_dataset_checksum
        ),
        preprocessing_config_id=rec.preprocessing_config_id,
        preprocessing_config_version=rec.preprocessing_config_version,
        name=rec.name,
        description=rec.description,
        target_column=rec.target_column,
        problem_type=rec.problem_type,
        status=rec.status,
        schema_version=rec.schema_version,
        version=rec.version,
        latest_split_id=rec.latest_split_id,
        config=parsed,
        created_at=rec.created_at.isoformat(),
        updated_at=rec.updated_at.isoformat(),
    )


def _to_split_response(
    rec: DatasetSplit, *, current_dataset_checksum: str | None
) -> DatasetSplitResponse:
    return DatasetSplitResponse(
        split_id=rec.id,
        experiment_id=rec.experiment_id,
        dataset_id=rec.dataset_id,
        dataset_checksum=rec.dataset_checksum,
        checksum_matches_dataset=(
            current_dataset_checksum is not None
            and rec.dataset_checksum == current_dataset_checksum
        ),
        experiment_version=rec.experiment_version,
        mode=rec.mode,
        strategy=rec.strategy,
        random_state=rec.random_state,
        manifest_sha256=rec.manifest_sha256,
        train_count=rec.train_count,
        validation_count=rec.validation_count,
        test_count=rec.test_count,
        excluded_count=rec.excluded_count,
        quality=json.loads(rec.quality_summary_json),
        created_at=rec.created_at.isoformat(),
    )


def _to_snapshot_response(rec: ExperimentSnapshot) -> ExperimentSnapshotResponse:
    return ExperimentSnapshotResponse(
        id=rec.id,
        experiment_id=rec.experiment_id,
        dataset_id=rec.dataset_id,
        dataset_checksum=rec.dataset_checksum,
        experiment_version=rec.experiment_version,
        split_id=rec.split_id,
        snapshot_sha256=rec.snapshot_sha256,
        snapshot=json.loads(rec.snapshot_json),
        created_at=rec.created_at.isoformat(),
    )


class ExperimentService:
    """Orchestrates ML experiment configuration, readiness validation, splitting, and snapshots."""

    def __init__(
        self,
        access_service: DatasetAccessService,
        db_manager: DatabaseManager,
        storage_service: StorageService,
    ) -> None:
        self._access = access_service
        self._db = db_manager
        self._split_store = SplitManifestStore(storage_service)

    def _resolve_preprocessing(
        self,
        session: Any,
        dataset_id: str,
        prep_id: str | None,
    ) -> tuple[str | None, int | None, PreprocessingConfig | None]:
        if not prep_id:
            return None, None, None
        prep_repo = SQLAlchemyPreprocessingConfigRepository(session)
        rec = prep_repo.get_by_id(prep_id)
        if rec is None or rec.dataset_id != dataset_id:
            raise DatasetValidationError(
                "Referenced preprocessing configuration was not found for this dataset."
            )
        parsed = PreprocessingConfig.model_validate_json(rec.config_json)
        return rec.id, rec.version, parsed

    def recommend_problem(self, dataset_id: str, target_column: str) -> dict[str, Any]:
        ds_rec = self._access.get_dataset_or_raise(dataset_id)
        cache_key = (ds_rec.id, ds_rec.sha256_checksum, target_column)
        cached = _problem_rec_cache.get(cache_key)
        if cached is not None:
            _problem_rec_cache.move_to_end(cache_key)
            return copy.deepcopy(cached)

        _, df = self._access.load_ready_dataframe(ds_rec.id)
        try:
            result = recommend_problem_type(df, target_column)
        except ExperimentError as exc:
            raise DatasetValidationError(str(exc)) from exc

        _problem_rec_cache[cache_key] = copy.deepcopy(result)
        _problem_rec_cache.move_to_end(cache_key)
        while len(_problem_rec_cache) > _PROBLEM_REC_CACHE_MAX:
            _problem_rec_cache.popitem(last=False)
        return result

    def create_experiment(
        self, dataset_id: str, config: ExperimentConfig
    ) -> ExperimentRecordResponse:
        ds_rec = self._access.get_dataset_or_raise(dataset_id)

        with self._db.session_scope() as session:
            prep_id, prep_ver, prep_snap = self._resolve_preprocessing(
                session, ds_rec.id, config.preprocessing_config_id
            )
            normalized = config.model_copy(
                deep=True,
                update={
                    "schema_version": EXPERIMENT_SCHEMA_VERSION,
                    "dataset_id": ds_rec.id,
                    "dataset_checksum": ds_rec.sha256_checksum,
                    "preprocessing_config_id": prep_id,
                    "preprocessing_config_version": prep_ver,
                    "preprocessing_config_snapshot": prep_snap
                    or config.preprocessing_config_snapshot,
                    "version": 1,
                },
            )
            repo = SQLAlchemyExperimentRepository(session)
            created = repo.create(
                ExperimentCreateParams(
                    dataset_id=ds_rec.id,
                    dataset_checksum=ds_rec.sha256_checksum,
                    preprocessing_config_id=prep_id,
                    preprocessing_config_version=prep_ver,
                    name=normalized.name,
                    description=normalized.description,
                    target_column=normalized.target_column,
                    problem_type=normalized.problem_type.value,
                    status=ExperimentStatus.DRAFT.value,
                    schema_version=normalized.schema_version,
                    config_json=normalized.model_dump_json(),
                )
            )
            return _to_experiment_response(
                created,
                dataset_display_name=ds_rec.display_name,
                current_dataset_checksum=ds_rec.sha256_checksum,
            )

    def list_experiments(
        self,
        *,
        dataset_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> ExperimentListResponse:
        norm_ds_id = validate_dataset_id(dataset_id) if dataset_id is not None else None
        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            ds_repo = SQLAlchemyDatasetRepository(session)
            items, total = repo.list_experiments(dataset_id=norm_ds_id, limit=limit, offset=offset)
            responses: list[ExperimentRecordResponse] = []
            for item in items:
                ds = ds_repo.get_by_id(item.dataset_id)
                responses.append(
                    _to_experiment_response(
                        item,
                        dataset_display_name=ds.display_name if ds else None,
                        current_dataset_checksum=ds.sha256_checksum if ds else None,
                    )
                )
            return ExperimentListResponse(
                items=responses,
                pagination=PaginationMeta(
                    total=total,
                    limit=limit,
                    offset=offset,
                    has_more=(offset + len(responses)) < total,
                ),
            )

    def get_experiment(self, experiment_id: str) -> ExperimentRecordResponse:
        norm_id = _validate_experiment_id(experiment_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            rec = repo.get_by_id(norm_id)
            if rec is None:
                raise ExperimentNotFoundError()
            ds_repo = SQLAlchemyDatasetRepository(session)
            ds = ds_repo.get_by_id(rec.dataset_id)
            return _to_experiment_response(
                rec,
                dataset_display_name=ds.display_name if ds else None,
                current_dataset_checksum=ds.sha256_checksum if ds else None,
            )

    def update_experiment(
        self, experiment_id: str, payload: ExperimentUpdateRequest
    ) -> ExperimentRecordResponse:
        norm_id = _validate_experiment_id(experiment_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            existing = repo.get_by_id(norm_id)
            if existing is None:
                raise ExperimentNotFoundError()
            ds_repo = SQLAlchemyDatasetRepository(session)
            ds = ds_repo.get_by_id(existing.dataset_id)
            cur_checksum = ds.sha256_checksum if ds else existing.dataset_checksum

            new_name = payload.name
            new_desc = payload.description
            new_target: str | None = None
            new_ptype: str | None = None
            update_prep = False
            prep_id: str | None = None
            prep_ver: int | None = None
            config_json: str | None = None

            if payload.config is not None:
                prep_id, prep_ver, prep_snap = self._resolve_preprocessing(
                    session, existing.dataset_id, payload.config.preprocessing_config_id
                )
                update_prep = True
                normalized = payload.config.model_copy(
                    deep=True,
                    update={
                        "dataset_id": existing.dataset_id,
                        "dataset_checksum": cur_checksum,
                        "name": new_name or payload.config.name,
                        "description": new_desc
                        if new_desc is not None
                        else payload.config.description,
                        "preprocessing_config_id": prep_id,
                        "preprocessing_config_version": prep_ver,
                        "preprocessing_config_snapshot": prep_snap
                        or payload.config.preprocessing_config_snapshot,
                    },
                )
                new_name = normalized.name
                new_desc = normalized.description
                new_target = normalized.target_column
                new_ptype = normalized.problem_type.value
                config_json = normalized.model_dump_json()

            updated = repo.update(
                norm_id,
                ExperimentUpdateParams(
                    name=new_name,
                    description=new_desc,
                    target_column=new_target,
                    problem_type=new_ptype,
                    status=ExperimentStatus.DRAFT.value,
                    preprocessing_config_id=prep_id,
                    preprocessing_config_version=prep_ver,
                    update_preprocessing_ref=update_prep,
                    config_json=config_json,
                    dataset_checksum=cur_checksum,
                ),
            )
            if updated is None:
                raise ExperimentNotFoundError()
            return _to_experiment_response(
                updated,
                dataset_display_name=ds.display_name if ds else None,
                current_dataset_checksum=cur_checksum,
            )

    def duplicate_experiment(
        self, experiment_id: str, *, new_name: str | None = None
    ) -> ExperimentRecordResponse:
        norm_id = _validate_experiment_id(experiment_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            cloned = repo.duplicate(norm_id, new_name=new_name)
            if cloned is None:
                raise ExperimentNotFoundError()
            ds_repo = SQLAlchemyDatasetRepository(session)
            ds = ds_repo.get_by_id(cloned.dataset_id)
            return _to_experiment_response(
                cloned,
                dataset_display_name=ds.display_name if ds else None,
                current_dataset_checksum=ds.sha256_checksum if ds else None,
            )

    def delete_experiment(self, experiment_id: str) -> ExperimentDeleteResponse:
        norm_id = _validate_experiment_id(experiment_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            deleted, manifest_keys = repo.delete(norm_id)
            if not deleted:
                raise ExperimentNotFoundError()
        for key in manifest_keys:
            self._split_store.delete(key)
        return ExperimentDeleteResponse(id=norm_id, deleted=True)

    def validate_experiment(self, experiment_id: str) -> dict[str, Any]:
        exp_resp = self.get_experiment(experiment_id)
        ds_rec, df = self._access.load_ready_dataframe(exp_resp.dataset_id)

        prep_cfg: PreprocessingConfig | None = None
        if exp_resp.preprocessing_config_id:
            with self._db.session_scope() as session:
                _, _, prep_cfg = self._resolve_preprocessing(
                    session, ds_rec.id, exp_resp.preprocessing_config_id
                )

        result = validate_experiment_readiness(
            df,
            exp_resp.config,
            dataset_checksum=ds_rec.sha256_checksum,
            preprocessing_config=prep_cfg,
        )

        # Persist verified status honestly ('ready_for_training' or 'invalid').
        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            repo.set_status(exp_resp.id, result["status"])

        return {"experiment_id": exp_resp.id, **result}

    def generate_split(self, experiment_id: str) -> DatasetSplitResponse:
        exp_resp = self.get_experiment(experiment_id)
        ds_rec, df = self._access.load_ready_dataframe(exp_resp.dataset_id)
        cfg = exp_resp.config

        feat_res = validate_feature_selection(
            df,
            target_column=cfg.target_column,
            selected_features=cfg.selected_features,
            excluded_features=cfg.excluded_features,
            group_column=cfg.split.group_column,
            time_column=cfg.split.time_column,
            include_split_columns_as_features=cfg.split.include_split_columns_as_features,
        )
        if not feat_res["valid"]:
            raise DatasetValidationError(feat_res["errors"][0]["message"])

        try:
            view = prepare_eligible_dataset(
                df,
                target_column=cfg.target_column,
                problem_type=cfg.problem_type.value,
                selected_features=feat_res["effective_features"],
                missing_target_policy=cfg.missing_target_policy,
                group_column=cfg.split.group_column,
                time_column=cfg.split.time_column,
            )
            split_result = generate_dataset_split(
                view, cfg.split, problem_type=cfg.problem_type.value
            )
        except ExperimentError as exc:
            raise DatasetValidationError(str(exc)) from exc

        quality = analyze_split_quality(
            df,
            split_result,
            target_column=cfg.target_column,
            problem_type=cfg.problem_type.value,
            selected_features=feat_res["effective_features"],
            group_column=cfg.split.group_column,
            time_column=cfg.split.time_column,
        )

        stored = self._split_store.save(
            dataset_id=ds_rec.id,
            dataset_checksum=ds_rec.sha256_checksum,
            experiment_version=exp_resp.version,
            split_result=split_result,
        )

        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyExperimentRepository(session)
                rec = repo.create_split(
                    SplitRecordCreateParams(
                        split_id=stored.split_id,
                        experiment_id=exp_resp.id,
                        dataset_id=ds_rec.id,
                        dataset_checksum=ds_rec.sha256_checksum,
                        experiment_version=exp_resp.version,
                        mode=stored.mode,
                        strategy=stored.strategy,
                        random_state=stored.random_state,
                        manifest_storage_key=stored.storage_key,
                        manifest_sha256=stored.manifest_sha256,
                        train_count=stored.train_count,
                        validation_count=stored.validation_count,
                        test_count=stored.test_count,
                        excluded_count=stored.excluded_count,
                        quality_summary_json=json.dumps(quality, allow_nan=False),
                    )
                )
                return _to_split_response(rec, current_dataset_checksum=ds_rec.sha256_checksum)
        except Exception:
            self._split_store.delete(stored.storage_key)
            raise

    def get_latest_split(self, experiment_id: str) -> DatasetSplitResponse:
        exp_resp = self.get_experiment(experiment_id)
        ds_rec = self._access.get_dataset_or_raise(exp_resp.dataset_id)

        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            split_rec = repo.get_latest_split(exp_resp.id)
            if split_rec is None:
                raise SplitNotFoundError()
            # Verify persisted manifest integrity & dataset checksum before serving.
            try:
                self._split_store.load_verified(
                    storage_key=split_rec.manifest_storage_key,
                    expected_dataset_checksum=ds_rec.sha256_checksum,
                    expected_manifest_sha256=split_rec.manifest_sha256,
                )
            except ExperimentError as exc:
                raise DatasetValidationError(str(exc)) from exc
            return _to_split_response(split_rec, current_dataset_checksum=ds_rec.sha256_checksum)

    def create_snapshot(self, experiment_id: str) -> ExperimentSnapshotResponse:
        exp_resp = self.get_experiment(experiment_id)
        ds_rec = self._access.get_dataset_or_raise(exp_resp.dataset_id)

        with self._db.session_scope() as session:
            _, _, prep_snap = self._resolve_preprocessing(
                session, ds_rec.id, exp_resp.preprocessing_config_id
            )
            snapshot_payload = build_immutable_snapshot(
                experiment_id=exp_resp.id,
                experiment_version=exp_resp.version,
                dataset_id=ds_rec.id,
                dataset_checksum=ds_rec.sha256_checksum,
                experiment_config=exp_resp.config,
                preprocessing_config_snapshot=prep_snap
                or exp_resp.config.preprocessing_config_snapshot,
                split_id=exp_resp.latest_split_id,
            )
            repo = SQLAlchemyExperimentRepository(session)
            rec = repo.create_snapshot(
                SnapshotCreateParams(
                    experiment_id=exp_resp.id,
                    dataset_id=ds_rec.id,
                    dataset_checksum=ds_rec.sha256_checksum,
                    experiment_version=exp_resp.version,
                    split_id=exp_resp.latest_split_id,
                    snapshot_sha256=snapshot_payload.snapshot_sha256,
                    snapshot_json=snapshot_payload.model_dump_json(),
                )
            )
            return _to_snapshot_response(rec)

    def list_snapshots(self, experiment_id: str) -> list[ExperimentSnapshotResponse]:
        exp_resp = self.get_experiment(experiment_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyExperimentRepository(session)
            return [_to_snapshot_response(s) for s in repo.list_snapshots(exp_resp.id)]
