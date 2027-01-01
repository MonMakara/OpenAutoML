"""Allowlisted internal subprocess worker for refit & report_generation unified jobs (AML-110)."""

import argparse
import json
import logging
import os
import sys
from typing import Any

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import LocalStorageService
from app.jobs.heartbeat import HeartbeatOwnershipService
from app.jobs.models import JobStatus, JobType
from app.repositories.job_repository import SQLAlchemyJobRepository

logger = logging.getLogger(__name__)


def _run_task(job_id: str, database_url: str, storage_dir: str) -> int:
    settings = Settings(database_url=database_url, storage_dir=storage_dir)
    db = DatabaseManager(database_url=database_url)
    _storage = LocalStorageService(settings.storage_dir)
    heartbeat = HeartbeatOwnershipService(db)
    token = os.environ.get("OPENAUTOML_OWNERSHIP_TOKEN", "")
    attempt_id = os.environ.get("OPENAUTOML_JOB_ATTEMPT_ID", "")

    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(job_id)
        if job is None:
            logger.error("Job '%s' not found in job_task_worker.", job_id)
            return 2
        job_type = job.job_type
        entity_id = job.entity_id
        request_cfg = json.loads(job.request_config_json) if job.request_config_json else {}

    if token:
        try:
            heartbeat.record_heartbeat(
                job_id=job_id,
                ownership_token=token,
                current_stage=f"executing_{job_type}",
            )
        except Exception:  # noqa: BLE001
            logger.debug("Skipping heartbeat update for job %s", job_id)

    summary: dict[str, Any] = {
        "job_type": job_type,
        "entity_id": entity_id,
        "handled_by": "job_task_worker",
        "config_keys": sorted(str(k) for k in request_cfg.keys()),
    }
    if job_type not in {JobType.REFIT.value, JobType.REPORT_GENERATION.value}:
        logger.error("Unsupported job_type '%s' for job_task_worker.", job_type)
        return 3

    task_kind = str(request_cfg.get("task_kind") or "")
    if task_kind == "batch_prediction":
        from app.inference.batch_prediction import BatchPredictionService

        def _on_progress(done: int, total: int) -> None:
            if token:
                try:
                    heartbeat.record_heartbeat(
                        job_id=job_id,
                        ownership_token=token,
                        current_stage="predicting_batch",
                        progress_current=done,
                        progress_total=total,
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("Skipping batch progress heartbeat for job %s", job_id)

        def _should_cancel() -> bool:
            with db.session_scope() as s:
                cur = SQLAlchemyJobRepository(s).get_job(job_id)
                return bool(cur and cur.cancel_requested)

        batch_svc = BatchPredictionService(
            db_manager=db, storage_service=_storage, settings=settings
        )
        res = batch_svc.execute_staged_batch(
            entity_id, on_progress=_on_progress, should_cancel=_should_cancel
        )
        summary["prediction_status"] = res.get("status")
        summary["successful_row_count"] = res.get("successful_row_count")
        summary["failed_row_count"] = res.get("failed_row_count")
    elif task_kind == "model_export":
        from app.inference.exporter import ModelExportService

        export_svc = ModelExportService(db_manager=db, storage_service=_storage, settings=settings)
        res = export_svc.execute_staged_export(entity_id)
        summary["export_status"] = res.get("status")
        summary["export_format"] = res.get("export_format")
        summary["sha256_checksum"] = res.get("sha256_checksum")

    if token and attempt_id:
        try:
            heartbeat.finalize_attempt_with_ownership(
                job_id=job_id,
                attempt_id=attempt_id,
                ownership_token=token,
                target_status=JobStatus.COMPLETED,
                exit_code=0,
                execution_summary=summary,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed finalizing job %s inside job_task_worker", job_id)
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAutoML internal job task worker")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--storage-dir", required=True)
    args = parser.parse_args(argv)
    return _run_task(args.job_id, args.database_url, args.storage_dir)


if __name__ == "__main__":
    sys.exit(main())
