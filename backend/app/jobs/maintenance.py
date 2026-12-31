"""Reference-aware storage and lifecycle maintenance for background jobs (Step 28 / AML-110)."""

from dataclasses import dataclass
from datetime import timedelta
import logging
import time
from typing import Any

from sqlalchemy import select

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.jobs.models import TERMINAL_JOB_STATUSES
from app.models.dataset import Dataset, utc_now
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit
from app.models.explainability import ExplainabilityRun
from app.models.job import BackgroundJob, JobAttempt
from app.models.optimization import OptimizationArtifact
from app.models.training import TrainingArtifact
from app.repositories.job_repository import SQLAlchemyJobRepository

logger = logging.getLogger(__name__)
PROTECTED_TEMP_FILENAMES: frozenset[str] = frozenset({".gitkeep", "execution_settings.json"})


@dataclass(frozen=True)
class MaintenanceReport:
    """Auditable summary of safe reference-aware maintenance actions performed."""

    removed_temp_files: int
    removed_expired_attempt_logs: int
    pruned_job_events: int
    reclaimed_bytes: int
    protected_references_checked: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "removed_temp_files": self.removed_temp_files,
            "removed_expired_attempt_logs": self.removed_expired_attempt_logs,
            "pruned_job_events": self.pruned_job_events,
            "reclaimed_bytes": self.reclaimed_bytes,
            "protected_references_checked": self.protected_references_checked,
        }


class JobStorageMaintenanceService:
    """Safely cleans expired temp logs & events without ever deleting referenced ML artifacts."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        storage_service: StorageService,
    ) -> None:
        self._db = db_manager
        self._settings = settings
        self._storage = storage_service

    def _collect_protected_storage_keys(self, session: Any) -> set[str]:
        """Collect all storage keys actively referenced by datasets, splits, models, evals, XAI."""
        protected: set[str] = set()
        queries = (
            select(Dataset.storage_key),
            select(DatasetSplit.manifest_storage_key),
            select(TrainingArtifact.storage_key),
            select(OptimizationArtifact.storage_key),
            select(ModelEvaluation.diagnostics_storage_key),
            select(ExplainabilityRun.results_storage_key),
        )
        for stmt in queries:
            for key in session.scalars(stmt).all():
                if key:
                    protected.add(str(key))
        return protected

    def run_cleanup(
        self,
        *,
        log_retention_days: int = 30,
        event_retention_days: int = 30,
        temp_file_max_age_seconds: int = 3600,
        active_job_ids: set[str] | None = None,
    ) -> MaintenanceReport:
        """Perform bounded, containment-checked, reference-aware storage maintenance."""
        active_ids = set(active_job_ids or set())
        now = utc_now()
        log_cutoff = now - timedelta(days=max(1, int(log_retention_days)))
        event_cutoff = now - timedelta(days=max(1, int(event_retention_days)))
        now_epoch = time.time()

        removed_temp = 0
        removed_logs = 0
        pruned_events = 0
        reclaimed_bytes = 0
        protected_count = 0

        # 1. Clean abandoned regular files inside storage/temporary/ strictly (no symlinks, no rmtree)
        temp_dir = self._settings.temporary_dir.resolve()
        if temp_dir.is_dir() and not temp_dir.is_symlink():
            for entry in temp_dir.iterdir():
                if entry.name in PROTECTED_TEMP_FILENAMES:
                    continue
                if entry.is_symlink() or not entry.is_file():
                    continue
                resolved = entry.resolve()
                if not resolved.is_relative_to(temp_dir):
                    continue
                if any(f"worker_{jid}_" in entry.name for jid in active_ids):
                    continue
                try:
                    stat = resolved.stat()
                except OSError:
                    continue
                age_sec = max(0.0, now_epoch - stat.st_mtime)
                if age_sec >= max(0, int(temp_file_max_age_seconds)):
                    try:
                        size = stat.st_size
                        resolved.unlink(missing_ok=True)
                        removed_temp += 1
                        reclaimed_bytes += size
                    except OSError:
                        logger.debug("Skipped temp file removal for %s", entry.name)

        # 2. Prune expired job events and expired terminal attempt logs safely
        terminal_values = tuple(st.value for st in TERMINAL_JOB_STATUSES)
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            protected_keys = self._collect_protected_storage_keys(session)
            protected_count = len(protected_keys)

            pruned_events = repo.prune_old_events(event_cutoff)

            stmt = (
                select(JobAttempt)
                .join(BackgroundJob, JobAttempt.job_id == BackgroundJob.id)
                .where(
                    BackgroundJob.status.in_(terminal_values),
                    JobAttempt.log_storage_key.is_not(None),
                    JobAttempt.completed_at.is_not(None),
                    JobAttempt.completed_at < log_cutoff,
                )
            )
            expired_attempts = list(session.scalars(stmt).all())
            for att in expired_attempts:
                key = att.log_storage_key
                if not key or key in protected_keys:
                    continue
                try:
                    if self._storage.exists("reports", key):
                        meta = self._storage.get_metadata("reports", key)
                        self._storage.delete_file("reports", key)
                        reclaimed_bytes += meta.size_bytes
                        removed_logs += 1
                    att.log_storage_key = None
                except Exception:  # noqa: BLE001
                    logger.debug("Skipped deleting attempt log key for attempt %s", att.id)

        return MaintenanceReport(
            removed_temp_files=removed_temp,
            removed_expired_attempt_logs=removed_logs,
            pruned_job_events=pruned_events,
            reclaimed_bytes=reclaimed_bytes,
            protected_references_checked=protected_count,
        )
