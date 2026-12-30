"""Bounded local subprocess manager for non-blocking background training execution."""

import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.core.database import DatabaseError, DatabaseManager
from app.ml_engine.training.common import (
    MAX_CONCURRENT_TRAINING_RUNS,
    TERMINAL_RUN_STATUSES,
    CandidateStatus,
    TrainingRunStatus,
    TrainingStage,
)
from app.models.dataset import utc_now
from app.repositories.training_repository import SQLAlchemyTrainingRepository
from app.services.exceptions import ServiceError

logger = logging.getLogger(__name__)
BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent


class TrainingConcurrencyError(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="TRAINING_CONCURRENCY_LIMIT", status_code=409)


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


class TrainingJobManager:
    """Spawns isolated worker subprocesses with bounded concurrency and safe cancellation."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent_runs: int = MAX_CONCURRENT_TRAINING_RUNS,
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
        """Mark stale active runs whose worker process no longer exists as `interrupted`."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                for run in repo.list_active_runs():
                    if run.id in self._procs and self._procs[run.id].poll() is None:
                        continue
                    if _pid_is_alive(run.worker_pid):
                        continue
                    repo.mark_run_interrupted(
                        run,
                        "Training run was interrupted because the application or worker stopped "
                        "before completion.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            # Database tables may not be migrated yet in minimal test fixtures.
            return 0
        return recovered

    def _wait_for_exiting_terminal_runs(self, *, timeout_seconds: float = 2.0) -> None:
        """If a worker already wrote a terminal DB status and is exiting Python, reap it cleanly."""
        with self._lock:
            candidates = list(self._procs.items())
        if not candidates:
            return
        terminal_procs: list[subprocess.Popen[bytes]] = []
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                for rid, proc in candidates:
                    rec = repo.get_run(rid)
                    if rec is not None and rec.status in TERMINAL_RUN_STATUSES:
                        terminal_procs.append(proc)
        except (OperationalError, DatabaseError):
            return
        for proc in terminal_procs:
            try:
                proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                pass

    def submit_run(self, run_id: str) -> int:
        """Launch an isolated worker subprocess for a persisted `TrainingRun`."""
        with self._lock:
            self._reap_finished()
            at_capacity = len(self._procs) >= self._max_concurrent
        if at_capacity:
            self._wait_for_exiting_terminal_runs()

        with self._lock:
            self._reap_finished()
            if run_id in self._procs:
                raise TrainingConcurrencyError("This training run is already executing.")
            if len(self._procs) >= self._max_concurrent:
                raise TrainingConcurrencyError(
                    f"Maximum concurrent training runs ({self._max_concurrent}) already active. "
                    "Wait for the active run to finish or cancel it first."
                )

            env = dict(os.environ)
            # Prevent nested OpenMP/BLAS thread oversubscription inside worker processes.
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"
            env["PYTHONUNBUFFERED"] = "1"

            cmd = [
                sys.executable,
                "-m",
                "app.services.training_worker",
                "--run-id",
                run_id,
                "--database-url",
                self._settings.resolved_database_url,
                "--storage-dir",
                str(self._settings.storage_dir.resolve()),
            ]
            proc = subprocess.Popen(  # noqa: S603 — fixed internal python module invocation
                cmd,
                cwd=str(BACKEND_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._procs[run_id] = proc
            pid = int(proc.pid)

        # Watcher thread cleans up process handle & catches unexpected worker crashes.
        watcher = threading.Thread(
            target=self._watch_process,
            args=(run_id, proc),
            daemon=True,
            name=f"train-watch-{run_id[:8]}",
        )
        watcher.start()
        return pid

    def _watch_process(self, run_id: str, proc: subprocess.Popen[bytes]) -> None:
        rc = proc.wait()
        with self._lock:
            self._procs.pop(run_id, None)

        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                run = repo.get_run(run_id)
                if run is None or run.status in TERMINAL_RUN_STATUSES:
                    return
                now = utc_now()
                if run.cancel_requested:
                    repo.update_run_fields(
                        run,
                        status=TrainingRunStatus.CANCELLED.value,
                        current_stage=TrainingStage.CANCELLED.value,
                        completed_at=now,
                    )
                    for cand in repo.list_candidates(run_id):
                        if cand.status in (
                            CandidateStatus.PENDING.value,
                            CandidateStatus.RUNNING.value,
                        ):
                            repo.update_candidate_fields(
                                cand,
                                status=CandidateStatus.CANCELLED.value,
                                error_code="Cancelled",
                                error_message="Training run was cancelled.",
                            )
                else:
                    repo.update_run_fields(
                        run,
                        status=TrainingRunStatus.FAILED.value,
                        current_stage=TrainingStage.FAILED.value,
                        error_message=f"Training worker exited unexpectedly (code {rc}).",
                        completed_at=now,
                    )
        except Exception:  # noqa: BLE001
            logger.exception("Failed updating run %s after worker exit", run_id)

    def request_cancel(self, run_id: str, *, grace_seconds: float = 2.0) -> str:
        """Request safe cancellation; transitions to `cancelled` only after execution stops."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            run = repo.get_run(run_id)
            if run is None:
                return TrainingRunStatus.FAILED.value
            if run.status in TERMINAL_RUN_STATUSES:
                return run.status
            repo.update_run_fields(
                run,
                cancel_requested=True,
                status=TrainingRunStatus.CANCELLING.value,
            )

        with self._lock:
            proc = self._procs.get(run_id)

        if proc is None or proc.poll() is not None:
            # No live worker remains — safe to finalize as cancelled immediately.
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                run = repo.get_run(run_id)
                if run is not None and run.status not in TERMINAL_RUN_STATUSES:
                    now = utc_now()
                    repo.update_run_fields(
                        run,
                        status=TrainingRunStatus.CANCELLED.value,
                        current_stage=TrainingStage.CANCELLED.value,
                        completed_at=now,
                    )
                    for cand in repo.list_candidates(run_id):
                        if cand.status in (
                            CandidateStatus.PENDING.value,
                            CandidateStatus.RUNNING.value,
                        ):
                            repo.update_candidate_fields(
                                cand,
                                status=CandidateStatus.CANCELLED.value,
                                error_code="Cancelled",
                                error_message="Training run was cancelled.",
                            )
            return TrainingRunStatus.CANCELLED.value

        # Escalate to SIGTERM if cooperative cancel does not stop within grace period.
        def _enforce_stop() -> None:
            deadline = time.monotonic() + max(0.2, grace_seconds)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return
                time.sleep(0.1)
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    return
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass

        threading.Thread(target=_enforce_stop, daemon=True).start()
        return TrainingRunStatus.CANCELLING.value

    def shutdown(self) -> None:
        """Terminate any active worker subprocesses cleanly on application shutdown."""
        with self._lock:
            active = list(self._procs.items())
        for _rid, proc in active:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3.0)
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except OSError:
                        pass
        with self._lock:
            self._procs.clear()
