"""Dataset preview and exploratory analysis routes (owned by task AML-022).

Planned endpoints to be implemented in AML-022:
- GET /api/datasets/{dataset_id}/preview
- GET /api/datasets/{dataset_id}/analysis
"""

from fastapi import APIRouter

router = APIRouter(prefix="/api/datasets", tags=["datasets"])
