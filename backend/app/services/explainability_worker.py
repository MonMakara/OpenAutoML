"""Isolated subprocess worker executing one ExplainabilityRun."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

from app.api.dependencies import create_default_storage_service
from app.core.config import get_settings
from app.core.database import DatabaseManager
from app.models.dataset import utc_now
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.explainability_repository import SQLAlchemyExplainabilityRepository
from app.schemas.explainability import ExplainabilityRunCreateRequest
from app.services.dataset_access import DatasetAccessService
from app.services.explainability_service import ExplainabilityService

_ABS_PATH_RE = re.compile(
    r"(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\(?:[A-Za-z0-9._ -]+\\)+[A-Za-z0-9._ -]*"
)


def _redact_paths(message: str, storage_dir: Path) -> str:
    cleaned = message.replace(str(storage_dir), "<storage>")
    cleaned = cleaned.replace(str(storage_dir.resolve()), "<storage>")
    cleaned = _ABS_PATH_RE.sub("<path>", cleaned)
    return cleaned[:1000]


def run_worker(run_id: str) -> int:
    settings = get_settings()
    db_manager = DatabaseManager.from_settings(settings)
    storage = create_default_storage_service(settings)
    start = time.monotonic()

    try:
        with db_manager.session_scope() as session:
            repo = SQLAlchemyExplainabilityRepository(session)
            rec = repo.get(run_id)
            if rec is None:
                return 1
            if rec.cancel_requested:
                repo.update_fields(rec, status="cancelled", completed_at=utc_now())
                return 0
            repo.update_fields(
                rec,
                status="running",
                worker_pid=os.getpid(),
                started_at=utc_now(),
            )
            params = json.loads(rec.parameters_json or "{}")

        with db_manager.session_scope() as session:
            ds_repo = SQLAlchemyDatasetRepository(session)
            access = DatasetAccessService(ds_repo, storage, settings)
            service = ExplainabilityService(
                access_service=access,
                db_manager=db_manager,
                storage_service=storage,
            )
            payload = ExplainabilityRunCreateRequest(**params)
            service.execute_persisted_run(run_id, payload, elapsed_start=start)
        return 0
    except Exception as exc:
        with db_manager.session_scope() as session:
            repo = SQLAlchemyExplainabilityRepository(session)
            rec = repo.get(run_id)
            if rec is not None and rec.status not in {"cancelled", "interrupted"}:
                repo.update_fields(
                    rec,
                    status="failed",
                    error_message=_redact_paths(str(exc), Path(settings.storage_dir)),
                    completed_at=utc_now(),
                    duration_seconds=round(time.monotonic() - start, 4),
                )
        return 1
    finally:
        db_manager.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAutoML Explainability Worker")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    return run_worker(args.run_id)


if __name__ == "__main__":
    sys.exit(main())
