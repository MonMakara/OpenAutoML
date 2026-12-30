"""Dataset upload and lifecycle management routes (owned by task AML-021).

Planned endpoints to be implemented in AML-021:
- POST   /api/datasets/upload
- GET    /api/datasets
- GET    /api/datasets/{dataset_id}
- PATCH  /api/datasets/{dataset_id}
- DELETE /api/datasets/{dataset_id}
- GET    /api/datasets/{dataset_id}/download
"""

from fastapi import APIRouter

router = APIRouter(prefix="/api/datasets", tags=["datasets"])
