"""ML Experiment Configuration, Data Splitting, and Reference Catalog REST API routes (AML-050)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, status

from app.api.dependencies import get_dataset_access_service
from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.ml_engine.experiments.common import UNSUPPORTED_PROBLEM_TYPES, ProblemType
from app.ml_engine.experiments.cross_validation import CV_GOVERNANCE_NOTE, CV_STRATEGIES_CATALOG
from app.ml_engine.experiments.data_splitter import SPLITTING_STRATEGIES_CATALOG
from app.ml_engine.experiments.imbalance import (
    IMBALANCE_INTEGRATION_RULES,
    IMBALANCE_STRATEGIES_CATALOG,
)
from app.ml_engine.experiments.metrics_registry import list_metrics_for_problem_type
from app.ml_engine.experiments.resources import (
    RESOURCE_ENFORCEMENT_DISCLAIMER,
    RESOURCE_PROFILES,
)
from app.repositories.experiment_repository import (
    DEFAULT_EXPERIMENT_LIST_LIMIT,
    MAX_EXPERIMENT_LIST_LIMIT,
)
from app.schemas import ErrorResponse
from app.schemas.experiment import (
    DatasetSplitResponse,
    ExperimentCreateRequest,
    ExperimentDeleteResponse,
    ExperimentDuplicateRequest,
    ExperimentListResponse,
    ExperimentRecordResponse,
    ExperimentSnapshotResponse,
    ExperimentUpdateRequest,
    ProblemRecommendationRequest,
)
from app.services.dataset_access import DatasetAccessService
from app.services.experiment_service import ExperimentService

router = APIRouter(tags=["experiments"])

_COMMON_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_experiment_service(
    request: Request,
    access_service: DatasetAccessService = Depends(get_dataset_access_service),  # noqa: B008
) -> ExperimentService:
    db_manager: DatabaseManager = request.app.state.db_manager
    storage_service: StorageService = request.app.state.storage_service
    return ExperimentService(
        access_service=access_service,
        db_manager=db_manager,
        storage_service=storage_service,
    )


# --- Reference Metadata Catalogs ---


@router.get("/api/ml/problem-types")
def get_ml_problem_types_endpoint() -> dict[str, Any]:
    """Return supported and explicitly unsupported ML problem types."""
    return {
        "supported": [
            {
                "id": ProblemType.BINARY_CLASSIFICATION.value,
                "label": "Binary Classification",
                "description": "Predict one of exactly two mutually exclusive target classes.",
            },
            {
                "id": ProblemType.MULTICLASS_CLASSIFICATION.value,
                "label": "Multiclass Classification",
                "description": "Predict one of three or more discrete target classes.",
            },
            {
                "id": ProblemType.REGRESSION.value,
                "label": "Regression",
                "description": "Predict a continuous numerical target value.",
            },
        ],
        "unsupported": list(UNSUPPORTED_PROBLEM_TYPES),
    }


@router.get("/api/ml/metrics")
def get_ml_metrics_endpoint(
    problem_type: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Return task-aware evaluation metrics registry."""
    return {
        "problem_type": problem_type,
        "metrics": list_metrics_for_problem_type(problem_type),
    }


@router.get("/api/ml/splitting-strategies")
def get_ml_splitting_strategies_endpoint() -> dict[str, Any]:
    """Return supported dataset splitting strategies and default proportions."""
    return {
        "strategies": list(SPLITTING_STRATEGIES_CATALOG),
        "recommended_defaults": {
            "train_test": {
                "train_size": 0.8,
                "validation_size": 0.0,
                "test_size": 0.2,
                "random_state": 42,
            },
            "train_validation_test": {
                "train_size": 0.7,
                "validation_size": 0.15,
                "test_size": 0.15,
                "random_state": 42,
            },
        },
    }


@router.get("/api/ml/cross-validation-strategies")
def get_ml_cv_strategies_endpoint() -> dict[str, Any]:
    """Return supported cross-validation strategies and governance rules."""
    return {
        "strategies": list(CV_STRATEGIES_CATALOG),
        "note": CV_GOVERNANCE_NOTE,
    }


@router.get("/api/ml/imbalance-strategies")
def get_ml_imbalance_strategies_endpoint() -> dict[str, Any]:
    """Return configurable class imbalance strategies and future fold integration rules."""
    return {
        "strategies": list(IMBALANCE_STRATEGIES_CATALOG),
        "integration_rules": list(IMBALANCE_INTEGRATION_RULES),
    }


@router.get("/api/ml/resource-profiles")
def get_ml_resource_profiles_endpoint() -> dict[str, Any]:
    """Return local training resource profiles and enforcement disclaimer."""
    return {
        "profiles": list(RESOURCE_PROFILES.values()),
        "disclaimer": RESOURCE_ENFORCEMENT_DISCLAIMER,
    }


# --- Dataset Problem Recommendation ---


@router.post(
    "/api/datasets/{dataset_id}/ml/problem-recommendation",
    responses=_COMMON_ERRORS,
)
def post_problem_recommendation_endpoint(
    dataset_id: str,
    payload: ProblemRecommendationRequest,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> dict[str, Any]:
    """Analyze a target column and return a user-confirmable ML problem recommendation."""
    return service.recommend_problem(dataset_id, payload.target_column)


# --- Experiment Lifecycle, Readiness, Splits & Snapshots ---


@router.post(
    "/api/experiments",
    response_model=ExperimentRecordResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def create_experiment_endpoint(
    payload: ExperimentCreateRequest,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> ExperimentRecordResponse:
    """Create a new draft ML experiment configuration."""
    return service.create_experiment(payload.dataset_id, payload.config)


@router.get(
    "/api/experiments",
    response_model=ExperimentListResponse,
    responses=_COMMON_ERRORS,
)
def list_experiments_endpoint(
    dataset_id: Annotated[str | None, Query()] = None,
    limit: Annotated[
        int, Query(ge=1, le=MAX_EXPERIMENT_LIST_LIMIT)
    ] = DEFAULT_EXPERIMENT_LIST_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> ExperimentListResponse:
    """List saved ML experiments with bounded pagination and optional dataset filtering."""
    return service.list_experiments(dataset_id=dataset_id, limit=limit, offset=offset)


@router.get(
    "/api/experiments/{experiment_id}",
    response_model=ExperimentRecordResponse,
    responses=_COMMON_ERRORS,
)
def get_experiment_endpoint(
    experiment_id: str,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> ExperimentRecordResponse:
    """Retrieve a saved ML experiment configuration by ID."""
    return service.get_experiment(experiment_id)


@router.patch(
    "/api/experiments/{experiment_id}",
    response_model=ExperimentRecordResponse,
    responses=_COMMON_ERRORS,
)
def update_experiment_endpoint(
    experiment_id: str,
    payload: ExperimentUpdateRequest,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> ExperimentRecordResponse:
    """Update a draft ML experiment configuration and increment its version."""
    return service.update_experiment(experiment_id, payload)


@router.post(
    "/api/experiments/{experiment_id}/duplicate",
    response_model=ExperimentRecordResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def duplicate_experiment_endpoint(
    experiment_id: str,
    payload: ExperimentDuplicateRequest | None = None,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> ExperimentRecordResponse:
    """Duplicate an existing ML experiment into a fresh v1 draft."""
    req = payload or ExperimentDuplicateRequest()
    return service.duplicate_experiment(experiment_id, new_name=req.name)


@router.delete(
    "/api/experiments/{experiment_id}",
    response_model=ExperimentDeleteResponse,
    responses=_COMMON_ERRORS,
)
def delete_experiment_endpoint(
    experiment_id: str,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> ExperimentDeleteResponse:
    """Delete an experiment and its split manifests/snapshots (preserves dataset & preprocessing)."""
    return service.delete_experiment(experiment_id)


@router.post(
    "/api/experiments/{experiment_id}/validate",
    responses=_COMMON_ERRORS,
)
def validate_experiment_endpoint(
    experiment_id: str,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> dict[str, Any]:
    """Run comprehensive training-readiness validation and persist honest status."""
    return service.validate_experiment(experiment_id)


@router.post(
    "/api/experiments/{experiment_id}/split",
    response_model=DatasetSplitResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def generate_experiment_split_endpoint(
    experiment_id: str,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> DatasetSplitResponse:
    """Generate and persist a reproducible split manifest with partition quality diagnostics."""
    return service.generate_split(experiment_id)


@router.get(
    "/api/experiments/{experiment_id}/split",
    response_model=DatasetSplitResponse,
    responses=_COMMON_ERRORS,
)
def get_experiment_split_endpoint(
    experiment_id: str,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> DatasetSplitResponse:
    """Retrieve and checksum-verify the latest split manifest for an experiment."""
    return service.get_latest_split(experiment_id)


@router.post(
    "/api/experiments/{experiment_id}/snapshot",
    response_model=ExperimentSnapshotResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def create_experiment_snapshot_endpoint(
    experiment_id: str,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> ExperimentSnapshotResponse:
    """Create an immutable frozen snapshot preserving experiment & preprocessing settings."""
    return service.create_snapshot(experiment_id)


@router.get(
    "/api/experiments/{experiment_id}/snapshots",
    response_model=list[ExperimentSnapshotResponse],
    responses=_COMMON_ERRORS,
)
def list_experiment_snapshots_endpoint(
    experiment_id: str,
    service: ExperimentService = Depends(_get_experiment_service),  # noqa: B008
) -> list[ExperimentSnapshotResponse]:
    """List immutable configuration snapshots created for an experiment."""
    return service.list_snapshots(experiment_id)
