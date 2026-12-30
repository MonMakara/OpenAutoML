"""Bounded local subprocess manager for non-blocking background hyperparameter optimization."""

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
from app.ml_engine.optimization.common import (
    MAX_CONCURRENT_OPTIMIZATION_RUNS,
    TERMINAL_OPTIMIZATION_STATUSES,
    OptimizationRunStatus,
    OptimizationStage,
    TrialStatus,
)
from app.models.dataset import utc_now
from app.repositories.optimization_repository import SQLAlchemyOptimizationRepository
from app.services.exceptions import ServiceError

logger = logging.getLogger(__name__)
BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent


class OptimizationConcurrencyError(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="OPTIMIZATION_CONCURRENCY_LIMIT", status_code=409)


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


class OptimizationJobManager:
    """Spawns isolated optimization worker subprocesses with bounded concurrency & recovery."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent_runs: int = MAX_CONCURRENT_OPTIMIZATION_RUNS,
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

    def _wait_for_exiting_terminal_runs(self, *, timeout_seconds: float = 2.0) -> None:
        with self._lock:
            candidates = list(self._procs.items())
        if not candidates:
            return
        terminal_procs: list[subprocess.Popen[bytes]] = []
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                for rid, proc in candidates:
                    rec = repo.get_run(rid)
                    if rec is not None and rec.status in TERMINAL_OPTIMIZATION_STATUSES:
                        terminal_procs.append(proc)
        except (OperationalError, DatabaseError):
            return
        for proc in terminal_procs:
            try:
                proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                pass

    def recover_interrupted_runs(self) -> int:
        """Mark stale active optimization runs whose worker process no longer exists as interrupted."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                for run in repo.list_active_runs():
                    if run.id in self._procs and self._procs[run.id].poll() is None:
                        continue
                    if _pid_is_alive(run.worker_pid):
                        continue
                    repo.mark_run_interrupted(
                        run,
                        "Optimization run was interrupted because the application or worker "
                        "stopped before completion. Completed trial records were preserved.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            return 0
        return recovered

    def submit_run(self, run_id: str) -> int:
        """Launch an isolated worker subprocess for a persisted `OptimizationRun`."""
        with self._lock:
            self._reap_finished()
            at_capacity = len(self._procs) >= self._max_concurrent
        if at_capacity:
            self._wait_for_exiting_terminal_runs()

        with self._lock:
            self._reap_finished()
            if run_id in self._procs:
                raise OptimizationConcurrencyError("This optimization run is already executing.")
            if len(self._procs) >= self._max_concurrent:
                raise OptimizationConcurrencyError(
                    f"Maximum concurrent optimization runs ({self._max_concurrent}) already "
                    "active. Wait for the active run to finish or cancel it first."
                )

            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"
            env["PYTHONUNBUFFERED"] = "1"

            cmd = [
                sys.executable,
                "-m",
                "app.services.optimization_worker",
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

        watcher = threading.Thread(
            target=self._watch_process,
            args=(run_id, proc),
            daemon=True,
            name=f"opt-watch-{run_id[:8]}",
        )
        watcher.start()
        return pid

    def _watch_process(self, run_id: str, proc: subprocess.Popen[bytes]) -> None:
        rc = proc.wait()
        with self._lock:
            self._procs.pop(run_id, None)

        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                run = repo.get_run(run_id)
                if run is None or run.status in TERMINAL_OPTIMIZATION_STATUSES:
                    return
                now = utc_now()
                if run.cancel_requested:
                    repo.update_run_fields(
                        run,
                        status=OptimizationRunStatus.CANCELLED.value,
                        current_stage=OptimizationStage.CANCELLED.value,
                        completed_at=now,
                    )
                    trials, _ = repo.list_trials(run_id)
                    for tr in trials:
                        if tr.status in (TrialStatus.PENDING.value, TrialStatus.RUNNING.value):
                            repo.update_trial_fields(
                                tr,
                                status=TrialStatus.CANCELLED.value,
                                error_code="Cancelled",
                                error_message="Optimization run was cancelled.",
                            )
                else:
                    repo.update_run_fields(
                        run,
                        status=OptimizationRunStatus.FAILED.value,
                        current_stage=OptimizationStage.FAILED.value,
                        error_message=f"Optimization worker exited unexpectedly (code {rc}).",
                        completed_at=now,
                    )
        except Exception:  # noqa: BLE001
            logger.exception("Failed updating optimization run %s after worker exit", run_id)

    def request_cancel(self, run_id: str, *, grace_seconds: float = 2.0) -> str:
        """Safely request cancellation; marks cancelled only once execution actually stops."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            run = repo.get_run(run_id)
            if run is None:
                return OptimizationRunStatus.FAILED.value
            if run.status in TERMINAL_OPTIMIZATION_STATUSES:
                return run.status
            repo.update_run_fields(
                run,
                cancel_requested=True,
                status=OptimizationRunStatus.CANCELLING.value,
            )

        with self._lock:
            proc = self._procs.get(run_id)

        if proc is None or proc.poll() is not None:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                run = repo.get_run(run_id)
                if run is not None and run.status not in TERMINAL_OPTIMIZATION_STATUSES:
                    repo.update_run_fields(
                        run,
                        status=OptimizationRunStatus.CANCELLED.value,
                        current_stage=OptimizationStage.CANCELLED.value,
                        completed_at=utc_now(),
                    )
            return OptimizationRunStatus.CANCELLED.value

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
        return OptimizationRunStatus.CANCELLING.value

    def shutdown(self) -> None:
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
