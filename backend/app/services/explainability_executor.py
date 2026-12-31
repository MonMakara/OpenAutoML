"""Bounded local subprocess manager for non-blocking background XAI execution."""

import logging
import os
from pathlib import Path
import subprocess
import sys
import threading

from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.core.database import DatabaseError, DatabaseManager
from app.models.dataset import utc_now
from app.repositories.explainability_repository import SQLAlchemyExplainabilityRepository
from app.services.exceptions import ServiceError

logger = logging.getLogger(__name__)
BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
MAX_CONCURRENT_XAI_RUNS = 2
TERMINAL_XAI_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})


class ExplainabilityConcurrencyError(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="EXPLAINABILITY_CONCURRENCY_LIMIT", status_code=409)


def _pid_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class ExplainabilityJobManager:
    """Spawns isolated XAI worker subprocesses with bounded concurrency and cancellation."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent_runs: int = MAX_CONCURRENT_XAI_RUNS,
    ) -> None:
        self._db = db_manager
        self._settings = settings
        self._max_concurrent = max(1, int(max_concurrent_runs))
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def _reap_finished(self) -> None:
        finished = [rid for rid, proc in self._procs.items() if proc.poll() is not None]
        for rid in finished:
            self._procs.pop(rid, None)

    def recover_interrupted_runs(self) -> int:
        """Mark stale active XAI runs whose worker process no longer exists as `interrupted`."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyExplainabilityRepository(session)
                for rec in repo.list_active():
                    if rec.id in self._procs and self._procs[rec.id].poll() is None:
                        continue
                    if _pid_is_alive(rec.worker_pid):
                        continue
                    repo.mark_interrupted(
                        rec,
                        "Explainability run was interrupted because the application or worker "
                        "stopped before completion.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            return 0
        return recovered

    def submit_run(self, run_id: str) -> int:
        """Launch an isolated worker subprocess for a persisted `ExplainabilityRun`."""
        with self._lock:
            self._reap_finished()
            if len(self._procs) >= self._max_concurrent:
                raise ExplainabilityConcurrencyError(
                    f"Maximum concurrent explainability runs ({self._max_concurrent}) reached."
                )

            env = os.environ.copy()
            env["OPENAUTOML_STORAGE_DIR"] = str(self._settings.storage_dir)
            env["OPENAUTOML_DATABASE_URL"] = self._settings.resolved_database_url
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"

            proc = subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "app.services.explainability_worker",
                    "--run-id",
                    run_id,
                ],
                cwd=str(BACKEND_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._procs[run_id] = proc
            return int(proc.pid)

    def request_cancel(self, run_id: str) -> str:
        """Cooperate with worker cancellation and terminate if still active."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyExplainabilityRepository(session)
            rec = repo.get(run_id)
            if rec is None:
                return "not_found"
            if rec.status in TERMINAL_XAI_STATUSES:
                return rec.status
            repo.update_fields(rec, cancel_requested=True, status="cancelling")

        with self._lock:
            proc = self._procs.get(run_id)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
            with self._db.session_scope() as session:
                repo = SQLAlchemyExplainabilityRepository(session)
                rec = repo.get(run_id)
                if rec is not None and rec.status not in TERMINAL_XAI_STATUSES:
                    repo.update_fields(
                        rec,
                        status="cancelled",
                        completed_at=utc_now(),
                        error_message="Explainability run cancelled by user.",
                    )
            return "cancelled"
        return "cancelling"

    def shutdown(self) -> None:
        with self._lock:
            procs = list(self._procs.values())
            self._procs.clear()
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
