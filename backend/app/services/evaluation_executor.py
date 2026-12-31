"""Isolated subprocess job manager for bounded model evaluation execution (Step 21)."""

import logging
import os
from pathlib import Path
import subprocess  # noqa: S404
import sys
import threading
import time

from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.core.database import DatabaseError, DatabaseManager
from app.ml_engine.evaluation.common import (
    MAX_CONCURRENT_EVALUATIONS,
    TERMINAL_EVALUATION_STATUSES,
    EvaluationStatus,
)
from app.models.dataset import utc_now
from app.repositories.evaluation_repository import SQLAlchemyEvaluationRepository
from app.services.exceptions import ServiceError

logger = logging.getLogger(__name__)
_BACKEND_ROOT = Path(__file__).resolve().parents[2]


class EvaluationConcurrencyError(ServiceError):
    """Raised when the local concurrent evaluation execution cap is reached."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="EVALUATION_CONCURRENCY_LIMIT", status_code=409)


def _pid_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class EvaluationJobManager:
    """Manages isolated local subprocess execution for model evaluation jobs."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent: int = MAX_CONCURRENT_EVALUATIONS,
    ) -> None:
        self._db = db_manager
        self._settings = settings
        self._max_concurrent = max(1, int(max_concurrent))
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def _reap_finished(self) -> None:
        done = [eid for eid, proc in self._procs.items() if proc.poll() is not None]
        for eid in done:
            self._procs.pop(eid, None)

    def _wait_for_exiting_terminal(self, *, timeout_seconds: float = 2.0) -> None:
        with self._lock:
            candidates = list(self._procs.items())
        if not candidates:
            return
        terminal_procs: list[subprocess.Popen[bytes]] = []
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                for eid, proc in candidates:
                    rec = repo.get(eid)
                    if rec is not None and rec.status in TERMINAL_EVALUATION_STATUSES:
                        terminal_procs.append(proc)
        except (OperationalError, DatabaseError):
            return
        for proc in terminal_procs:
            try:
                proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                pass

    def recover_interrupted_evaluations(self) -> int:
        """Mark stale active evaluations whose worker process no longer exists as interrupted."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                for rec in repo.list_active():
                    if rec.id in self._procs and self._procs[rec.id].poll() is None:
                        continue
                    if _pid_is_alive(rec.worker_pid):
                        continue
                    repo.mark_interrupted(
                        rec,
                        "Evaluation job was interrupted because the application or worker stopped "
                        "before completion.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            return 0
        return recovered

    def submit(self, evaluation_id: str) -> int:
        """Launch an isolated worker subprocess for a persisted `ModelEvaluation`."""
        with self._lock:
            self._reap_finished()
            at_cap = len(self._procs) >= self._max_concurrent
        if at_cap:
            self._wait_for_exiting_terminal()

        with self._lock:
            self._reap_finished()
            if evaluation_id in self._procs:
                raise EvaluationConcurrencyError("This evaluation is already executing.")
            if len(self._procs) >= self._max_concurrent:
                raise EvaluationConcurrencyError(
                    f"Maximum concurrent evaluations ({self._max_concurrent}) already active. "
                    "Wait for the active evaluation to finish first."
                )

            env = dict(os.environ)
            env.setdefault("OMP_NUM_THREADS", "1")
            env.setdefault("OPENBLAS_NUM_THREADS", "1")
            env.setdefault("MKL_NUM_THREADS", "1")
            env["PYTHONUNBUFFERED"] = "1"

            cmd = [
                sys.executable,
                "-m",
                "app.services.evaluation_worker",
                "--evaluation-id",
                evaluation_id,
                "--database-url",
                self._settings.database_url,
                "--storage-dir",
                str(self._settings.storage_dir),
            ]
            proc = subprocess.Popen(  # noqa: S603
                cmd,
                cwd=str(_BACKEND_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._procs[evaluation_id] = proc
            pid = int(proc.pid)

        threading.Thread(
            target=self._watch_worker,
            args=(evaluation_id, proc),
            daemon=True,
        ).start()
        return pid

    def _watch_worker(self, evaluation_id: str, proc: subprocess.Popen[bytes]) -> None:
        rc = proc.wait()
        with self._lock:
            if self._procs.get(evaluation_id) is proc:
                self._procs.pop(evaluation_id, None)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                rec = repo.get(evaluation_id)
                if rec is None or rec.status in TERMINAL_EVALUATION_STATUSES or rec.is_immutable:
                    return
                now = utc_now()
                if rec.cancel_requested:
                    repo.update_fields(
                        rec,
                        status=EvaluationStatus.CANCELLED.value,
                        completed_at=now,
                    )
                else:
                    repo.update_fields(
                        rec,
                        status=EvaluationStatus.FAILED.value,
                        error_message=f"Evaluation worker exited unexpectedly (code {rc}).",
                        completed_at=now,
                    )
        except Exception:  # noqa: BLE001
            logger.exception("Failed updating evaluation %s after worker exit", evaluation_id)

    def request_cancel(self, evaluation_id: str, *, grace_seconds: float = 2.0) -> str:
        with self._db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            rec = repo.get(evaluation_id)
            if rec is None:
                return EvaluationStatus.FAILED.value
            if rec.status in TERMINAL_EVALUATION_STATUSES:
                return rec.status
            repo.update_fields(
                rec,
                cancel_requested=True,
                status=EvaluationStatus.CANCELLING.value,
            )

        with self._lock:
            proc = self._procs.get(evaluation_id)

        if proc is None or proc.poll() is not None:
            with self._db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                rec = repo.get(evaluation_id)
                if rec is not None and rec.status not in TERMINAL_EVALUATION_STATUSES:
                    repo.update_fields(
                        rec,
                        status=EvaluationStatus.CANCELLED.value,
                        completed_at=utc_now(),
                    )
            return EvaluationStatus.CANCELLED.value

        def _enforce() -> None:
            deadline = time.monotonic() + max(0.2, grace_seconds)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return
                time.sleep(0.1)
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except OSError:
                        pass

        threading.Thread(target=_enforce, daemon=True).start()
        return EvaluationStatus.CANCELLING.value

    def shutdown(self) -> None:
        with self._lock:
            active = list(self._procs.items())
        for _eid, proc in active:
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
