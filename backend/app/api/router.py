"""Central API router registry mounting independent feature routers."""

from fastapi import APIRouter

from app.api.dataset_inspection import router as dataset_inspection_router
from app.api.dataset_management import router as dataset_management_router
from app.api.eda import router as eda_router
from app.api.evaluation import router as evaluation_router
from app.api.experiments import router as experiments_router
from app.api.explainability import router as explainability_router
from app.api.health import router as health_router
from app.api.inference import router as inference_router
from app.api.jobs import router as jobs_router
from app.api.lifecycle import router as lifecycle_router
from app.api.optimization import router as optimization_router
from app.api.preprocessing import router as preprocessing_router
from app.api.training import router as training_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(dataset_management_router)
api_router.include_router(dataset_inspection_router)
api_router.include_router(eda_router)
api_router.include_router(preprocessing_router)
api_router.include_router(lifecycle_router)
api_router.include_router(experiments_router)
api_router.include_router(training_router)
api_router.include_router(optimization_router)
api_router.include_router(evaluation_router)
api_router.include_router(explainability_router)
api_router.include_router(jobs_router)
api_router.include_router(inference_router)
