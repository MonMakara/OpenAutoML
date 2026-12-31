"""Unified isolated subprocess worker manager with allowlisted entrypoints & PID safety."""

from collections.abc import Callable
from dataclasses import dataclass
import io
import logging
import os
from pathlib import Path
import re
import signal
import subprocess  # noqa: S404 — fixed allowlisted internal python -m invocations only
import sys
import threading
import time
from typing import Any

from app.core.config import Settings
from app.core.storage import StorageService
from app.jobs.exceptions import JobConfigurationError
from app.jobs.models import JobType
from app.jobs.queue import ClaimedJob

logger = logging.getLogger(__name__)
BACKEND_ROOT = Path(__file__).resolve().parents[2]
MAX_WORKER_LOG_BYTES = 256 * 1024  # 256 KiB cap per attempt log
_SAFE_ARG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_ABS_PATH_RE = re.compile(
    r"(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\(?:[A-Za-z0-9._ -]+\\)+[A-Za-z0-9._ -]*"
)

# Fixed, immutable allowlist of internal worker modules (no user-supplied commands ever).
ALLOWED_WORKER_MODULES: dict[str, str] = {
    JobType.TRAINING.value: "app.services.training_worker",
    JobType.OPTIMIZATION.value: "app.services.optimization_worker",
    JobType.EVALUATION.value: "app.services.evaluation_worker",
    JobType.EXPLAINABILITY.value: "app.services.explainability_worker",
    JobType.REFIT.value: "app.services.job_task_worker",
    JobType.REPORT_GENERATION.value: "app.services.job_task_worker",
}


def redact_worker_text(text: str, storage_dir: Path | None = None) -> str:
    """Scrub storage_dir and arbitrary OS filesystem paths from worker logs/errors."""
    cleaned = text
    if storage_dir is not None:
        cleaned = cleaned.replace(str(storage_dir), "<storage>")
        cleaned = cleaned.replace(str(storage_dir.resolve()), "<storage>")
    cleaned = _ABS_PATH_RE.sub("<path>", cleaned)
    return cleaned


def validate_worker_identifier(value: str, label: str = "entity_id") -> str:
    """Ensure CLI arguments passed to workers cannot inject flags or shell sequences."""
    cleaned = str(value).strip()
    if not _SAFE_ARG_ID_RE.match(cleaned):
        raise JobConfigurationError(
            f"Invalid {label} '{cleaned}': must match alphanumeric/hyphen/underscore pattern."
        )
    return cleaned


def read_process_start_ticks(pid: int | None) -> int | None:
    """Read Linux /proc/<pid>/stat field 22 (starttime in clock ticks) to guard against PID reuse."""
    if pid is None or pid <= 0 or os.name != "posix":
        return None
    stat_path = Path(f"/proc/{int(pid)}/stat")
    try:
        content = stat_path.read_text(encoding="utf-8")
        # Field 2 (comm) can contain spaces/parentheses; slice after the final ')'.
        rparen = content.rfind(")")
        if rparen == -1:
            return None
        fields = content[rparen + 2 :].split()
        # Field 3 is index 0 here -> field 22 (starttime) is index 19.
        if len(fields) > 19:
            return int(fields[19])
    except (OSError, ValueError):
        return None
    return None


def verify_owned_process(pid: int | None, expected_start_ticks: int | None) -> bool:
    """Return True only if PID is alive AND matches recorded start time (when available)."""
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists under another user — definitely not our worker.
        return False
    except OSError:
        return False

    if expected_start_ticks is not None:
        actual_ticks = read_process_start_ticks(pid)
        if actual_ticks is None or actual_ticks != expected_start_ticks:
            return False
    return True


def build_worker_command(
    *,
    job_type: str,
    job_id: str,
    entity_id: str,
    settings: Settings,
) -> list[str]:
    """Construct an allowlisted `python -m ...` argv vector for a job type."""
    module = ALLOWED_WORKER_MODULES.get(job_type)
    if module is None:
        raise JobConfigurationError(f"No allowlisted worker entrypoint for job_type '{job_type}'.")

    safe_job_id = validate_worker_identifier(job_id, "job_id")
    safe_entity_id = validate_worker_identifier(entity_id, "entity_id")
    db_url = settings.resolved_database_url
    storage_str = str(settings.storage_dir.resolve())

    if job_type == JobType.TRAINING.value:
        return [
            sys.executable,
            "-m",
            module,
            "--run-id",
            safe_entity_id,
            "--database-url",
            db_url,
            "--storage-dir",
            storage_str,
        ]
    if job_type == JobType.OPTIMIZATION.value:
        return [
            sys.executable,
            "-m",
            module,
            "--run-id",
            safe_entity_id,
            "--database-url",
            db_url,
            "--storage-dir",
            storage_str,
        ]
    if job_type == JobType.EVALUATION.value:
        return [
            sys.executable,
            "-m",
            module,
            "--evaluation-id",
            safe_entity_id,
            "--database-url",
            db_url,
            "--storage-dir",
            storage_str,
        ]
    if job_type == JobType.EXPLAINABILITY.value:
        return [
            sys.executable,
            "-m",
            module,
            "--run-id",
            safe_entity_id,
        ]
    return [
        sys.executable,
        "-m",
        module,
        "--job-id",
        safe_job_id,
        "--database-url",
        db_url,
        "--storage-dir",
        storage_str,
    ]


@dataclass
class WorkerHandle:
    """Live handle tracking one isolated worker subprocess and its bounded log capture."""

    job_id: str
    attempt_id: str
    attempt_number: int
    job_type: str
    entity_id: str
    worker_id: str
    ownership_token: str
    pid: int
    process_start_ticks: int | None
    proc: subprocess.Popen[bytes]
    temp_log_path: Path | None
    started_monotonic: float
    timeout_seconds: int


@dataclass(frozen=True)
class WorkerExitResult:
    """Structured summary emitted when a supervised worker subprocess exits."""

    job_id: str
    attempt_id: str
    attempt_number: int
    job_type: str
    entity_id: str
    worker_id: str
    ownership_token: str
    pid: int
    exit_code: int
    duration_seconds: float
    log_storage_key: str | None
    log_excerpt: str


class UnifiedWorkerManager:
    """Spawns, tracks, monitors, logs, and safely terminates isolated worker subprocesses."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage_service: StorageService | None = None,
        on_worker_exit: Callable[[WorkerExitResult], None] | None = None,
    ) -> None:
        self._settings = settings
        self._storage = storage_service
        self._on_worker_exit = on_worker_exit
        self._lock = threading.Lock()
        self._handles: dict[str, WorkerHandle] = {}

    def _build_worker_env(self, ticket: ClaimedJob) -> dict[str, str]:
        blas_threads = str(max(1, min(int(ticket.resource_config.get("blas_threads", 1)), 4)))
        env = dict(os.environ)
        env["OPENAUTOML_STORAGE_DIR"] = str(self._settings.storage_dir.resolve())
        env["OPENAUTOML_DATABASE_URL"] = self._settings.resolved_database_url
        env["OPENAUTOML_JOB_ID"] = ticket.job_id
        env["OPENAUTOML_JOB_ATTEMPT_ID"] = ticket.attempt_id
        env["OPENAUTOML_OWNERSHIP_TOKEN"] = ticket.ownership_token
        env["OMP_NUM_THREADS"] = blas_threads
        env["OPENBLAS_NUM_THREADS"] = blas_threads
        env["MKL_NUM_THREADS"] = blas_threads
        env["NUMEXPR_NUM_THREADS"] = blas_threads
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def start_worker(
        self,
        ticket: ClaimedJob,
        *,
        cmd_override: list[str] | None = None,
    ) -> WorkerHandle:
        """Spawn an isolated subprocess for a claimed job ticket (process-group isolated)."""
        cmd = (
            list(cmd_override)
            if cmd_override is not None
            else build_worker_command(
                job_type=ticket.job_type,
                job_id=ticket.job_id,
                entity_id=ticket.entity_id,
                settings=self._settings,
            )
        )
        env = self._build_worker_env(ticket)

        temp_dir = self._settings.temporary_dir
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_log_path = temp_dir / f"worker_{ticket.job_id}_{ticket.attempt_number}.log"

        log_fh = temp_log_path.open("wb")
        try:
            proc = subprocess.Popen(  # noqa: S603 — fixed allowlisted command, shell=False
                cmd,
                cwd=str(BACKEND_ROOT),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
        except Exception:
            log_fh.close()
            temp_log_path.unlink(missing_ok=True)
            raise
        finally:
            # Parent closes its duplicate FD; child keeps writing safely to the file.
            log_fh.close()

        pid = int(proc.pid)
        start_ticks = read_process_start_ticks(pid)
        timeout_sec = max(5, int(ticket.resource_config.get("timeout_seconds", 1800)))

        handle = WorkerHandle(
            job_id=ticket.job_id,
            attempt_id=ticket.attempt_id,
            attempt_number=ticket.attempt_number,
            job_type=ticket.job_type,
            entity_id=ticket.entity_id,
            worker_id=ticket.worker_id,
            ownership_token=ticket.ownership_token,
            pid=pid,
            process_start_ticks=start_ticks,
            proc=proc,
            temp_log_path=temp_log_path,
            started_monotonic=time.monotonic(),
            timeout_seconds=timeout_sec,
        )
        with self._lock:
            self._handles[ticket.job_id] = handle

        watcher = threading.Thread(
            target=self._watch_handle,
            args=(handle,),
            daemon=True,
            name=f"job-watch-{ticket.job_id[:8]}",
        )
        watcher.start()
        return handle

    def _finalize_bounded_log(self, temp_log_path: Path | None) -> tuple[str | None, str]:
        if temp_log_path is None or not temp_log_path.exists():
            return None, ""
        raw_bytes = b""
        try:
            with temp_log_path.open("rb") as fh:
                raw_bytes = fh.read(MAX_WORKER_LOG_BYTES + 1)
        except OSError:
            raw_bytes = b""
        finally:
            try:
                temp_log_path.unlink(missing_ok=True)
            except OSError:
                pass

        truncated = len(raw_bytes) > MAX_WORKER_LOG_BYTES
        text = raw_bytes[:MAX_WORKER_LOG_BYTES].decode("utf-8", errors="replace")
        if truncated:
            text += "\n... [worker log truncated at 256 KiB limit]"
        safe_text = redact_worker_text(text, self._settings.storage_dir)

        storage_key: str | None = None
        if safe_text.strip() and self._storage is not None:
            try:
                stored = self._storage.save_stream(
                    "reports",
                    io.BytesIO(safe_text.encode("utf-8")),
                    extension=".log",
                    max_file_size_bytes=MAX_WORKER_LOG_BYTES + 1024,
                )
                storage_key = stored.storage_key
            except Exception:  # noqa: BLE001
                logger.exception("Failed persisting worker log blob")
        return storage_key, safe_text[-2000:]

    def _watch_handle(self, handle: WorkerHandle) -> None:
        rc = handle.proc.wait()
        duration = round(max(0.0, time.monotonic() - handle.started_monotonic), 4)
        with self._lock:
            if self._handles.get(handle.job_id) is handle:
                self._handles.pop(handle.job_id, None)

        log_key, excerpt = self._finalize_bounded_log(handle.temp_log_path)
        result = WorkerExitResult(
            job_id=handle.job_id,
            attempt_id=handle.attempt_id,
            attempt_number=handle.attempt_number,
            job_type=handle.job_type,
            entity_id=handle.entity_id,
            worker_id=handle.worker_id,
            ownership_token=handle.ownership_token,
            pid=handle.pid,
            exit_code=int(rc),
            duration_seconds=duration,
            log_storage_key=log_key,
            log_excerpt=excerpt,
        )
        if self._on_worker_exit is not None:
            try:
                self._on_worker_exit(result)
            except Exception:  # noqa: BLE001
                logger.exception("Error in on_worker_exit callback for job %s", handle.job_id)

    def get_active_handles(self) -> list[WorkerHandle]:
        with self._lock:
            return [h for h in self._handles.values() if h.proc.poll() is None]

    def get_handle(self, job_id: str) -> WorkerHandle | None:
        with self._lock:
            return self._handles.get(job_id)

    def terminate_worker(
        self,
        job_id: str,
        *,
        grace_seconds: float = 2.0,
        force_after_grace: bool = True,
    ) -> bool:
        """Safely terminate an owned worker process group (verifying PID + start_ticks first)."""
        handle = self.get_handle(job_id)
        if handle is None or handle.proc.poll() is not None:
            return False

        if not verify_owned_process(handle.pid, handle.process_start_ticks):
            logger.warning(
                "Refused terminating pid=%s for job %s: process identity check failed.",
                handle.pid,
                job_id,
            )
            return False

        # Send SIGTERM to entire isolated process group on POSIX
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(handle.pid), signal.SIGTERM)
            else:
                handle.proc.terminate()
        except OSError:
            return handle.proc.poll() is not None

        deadline = time.monotonic() + max(0.1, float(grace_seconds))
        while time.monotonic() < deadline:
            if handle.proc.poll() is not None:
                return True
            time.sleep(0.05)

        if force_after_grace and handle.proc.poll() is None:
            if verify_owned_process(handle.pid, handle.process_start_ticks):
                try:
                    if os.name == "posix":
                        os.killpg(os.getpgid(handle.pid), signal.SIGKILL)
                    else:
                        handle.proc.kill()
                except OSError:
                    pass
                try:
                    handle.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        return handle.proc.poll() is not None

    def terminate_all(self, *, grace_seconds: float = 2.0) -> int:
        handles = self.get_active_handles()
        stopped = 0
        for h in handles:
            if self.terminate_worker(h.job_id, grace_seconds=grace_seconds):
                stopped += 1
        return stopped

    def list_worker_summaries(self) -> list[dict[str, Any]]:
        now_m = time.monotonic()
        return [
            {
                "worker_id": h.worker_id,
                "job_id": h.job_id,
                "attempt_id": h.attempt_id,
                "attempt_number": h.attempt_number,
                "job_type": h.job_type,
                "entity_id": h.entity_id,
                "pid": h.pid,
                "process_start_ticks": h.process_start_ticks,
                "alive": h.proc.poll() is None,
                "elapsed_seconds": round(max(0.0, now_m - h.started_monotonic), 2),
                "timeout_seconds": h.timeout_seconds,
            }
            for h in self.get_active_handles()
        ]
