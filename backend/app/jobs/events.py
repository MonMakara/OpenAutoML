"""Structured job event emission and bounded redacted log access (Step 18 / AML-110)."""

from datetime import timedelta
import json
from pathlib import Path
import re
from typing import Any

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.jobs.exceptions import JobNotFoundError
from app.jobs.models import JobEventView
from app.jobs.worker_manager import redact_worker_text
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository

STANDARD_JOB_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "job_submitted",
        "job_queued",
        "job_blocked",
        "worker_started",
        "candidate_started",
        "candidate_completed",
        "trial_completed",
        "heartbeat_stale",
        "retry_scheduled",
        "resume_requested",
        "cancellation_requested",
        "job_completed",
        "job_partially_completed",
        "job_failed",
        "job_cancelled",
        "job_interrupted",
        "job_timed_out",
    }
)

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "raw_rows",
    "dataset_rows",
)

_SECRET_PATTERN_RE = re.compile(
    r"(?i)(\b(?:password|passwd|secret|api[_-]?key|token|authorization|bearer)\b\s*[:=]\s*)"
    r"([^\s,;'\"]+)"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")

MAX_LOG_READ_BYTES = 64 * 1024
MAX_LINE_LENGTH = 1000


def sanitize_log_text(text: str, *, storage_dir: Path | None = None) -> str:
    """Redact OS paths, storage paths, secrets/tokens, and oversized raw data lines."""
    if not text:
        return ""
    cleaned = redact_worker_text(text, storage_dir=storage_dir)
    cleaned = _BEARER_RE.sub("Bearer <redacted>", cleaned)
    cleaned = _SECRET_PATTERN_RE.sub(r"\1<redacted>", cleaned)
    lines = cleaned.splitlines()
    bounded_lines = [
        line if len(line) <= MAX_LINE_LENGTH else f"{line[:MAX_LINE_LENGTH]}... [line truncated]"
        for line in lines
    ]
    return "\n".join(bounded_lines)


def sanitize_event_details(
    details: dict[str, Any] | None, *, storage_dir: Path | None = None
) -> dict[str, Any]:
    """Recursively scrub sensitive keys and filesystem paths from structured event payloads."""
    if not details:
        return {}
    sanitized: dict[str, Any] = {}
    for key, value in details.items():
        key_str = str(key)
        lower_key = key_str.lower()
        if any(s in lower_key for s in _SENSITIVE_KEY_SUBSTRINGS):
            sanitized[key_str] = "<redacted>"
        elif isinstance(value, str):
            sanitized[key_str] = sanitize_log_text(value, storage_dir=storage_dir)
        elif isinstance(value, dict):
            sanitized[key_str] = sanitize_event_details(value, storage_dir=storage_dir)
        elif isinstance(value, list):
            sanitized[key_str] = [
                sanitize_log_text(item, storage_dir=storage_dir)
                if isinstance(item, str)
                else (
                    sanitize_event_details(item, storage_dir=storage_dir)
                    if isinstance(item, dict)
                    else item
                )
                for item in value[:50]
            ]
        else:
            sanitized[key_str] = value
    return sanitized


class JobObservabilityService:
    """Manages structured job lifecycle events, bounded redacted logs, and retention pruning."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        storage_service: StorageService | None = None,
    ) -> None:
        self._db = db_manager
        self._settings = settings
        self._storage = storage_service

    def emit_event(
        self,
        *,
        job_id: str,
        event_type: str,
        message: str,
        severity: str = "info",
        attempt_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> JobEventView:
        safe_msg = sanitize_log_text(message, storage_dir=self._settings.storage_dir)
        safe_details = sanitize_event_details(details, storage_dir=self._settings.storage_dir)
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            if repo.get_job(job_id) is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            ev = repo.add_event(
                job_id=job_id,
                attempt_id=attempt_id,
                event_type=event_type,
                severity=severity,
                message=safe_msg,
                details=safe_details,
            )
            return JobEventView(
                id=ev.id,
                job_id=ev.job_id,
                attempt_id=ev.attempt_id,
                event_type=ev.event_type,
                severity=ev.severity,
                message=ev.message,
                details=json.loads(ev.details_json) if ev.details_json else {},
                created_at=ev.created_at,
            )

    def get_events(
        self,
        job_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[JobEventView], int]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            if repo.get_job(job_id) is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            rows, total = repo.list_events(job_id, limit=limit, offset=offset)
            views = [
                JobEventView(
                    id=r.id,
                    job_id=r.job_id,
                    attempt_id=r.attempt_id,
                    event_type=r.event_type,
                    severity=r.severity,
                    message=r.message,
                    details=json.loads(r.details_json) if r.details_json else {},
                    created_at=r.created_at,
                )
                for r in rows
            ]
            return views, total

    def get_logs(
        self,
        job_id: str,
        *,
        attempt_number: int | None = None,
        max_bytes: int = 32_768,
    ) -> dict[str, Any]:
        """Return bounded, redacted logs for the specified (or latest) attempt."""
        bounded_bytes = max(1024, min(int(max_bytes), MAX_LOG_READ_BYTES))
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            if repo.get_job(job_id) is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            attempts = repo.list_attempts(job_id)

        if not attempts:
            return {
                "job_id": job_id,
                "attempt_number": None,
                "source": "none",
                "truncated": False,
                "content": "",
            }

        target = attempts[-1]
        if attempt_number is not None:
            matched = [a for a in attempts if a.attempt_number == attempt_number]
            if not matched:
                raise JobNotFoundError(f"Attempt {attempt_number} not found for job '{job_id}'.")
            target = matched[0]

        raw_text = ""
        source = "none"
        truncated = False

        if target.log_storage_key and self._storage is not None:
            try:
                if self._storage.exists("reports", target.log_storage_key):
                    with self._storage.open_file("reports", target.log_storage_key) as fh:
                        chunk = fh.read(bounded_bytes + 1)
                    truncated = len(chunk) > bounded_bytes
                    raw_text = chunk[:bounded_bytes].decode("utf-8", errors="replace")
                    source = "stored_attempt_log"
            except Exception:  # noqa: BLE001
                raw_text = ""
                source = "unavailable"
        else:
            # Check live worker temp log safely inside temporary_dir
            temp_dir = self._settings.temporary_dir.resolve()
            candidate = (temp_dir / f"worker_{job_id}_{target.attempt_number}.log").resolve()
            if candidate.parent == temp_dir and candidate.is_file():
                try:
                    with candidate.open("rb") as fh:
                        chunk = fh.read(bounded_bytes + 1)
                    truncated = len(chunk) > bounded_bytes
                    raw_text = chunk[:bounded_bytes].decode("utf-8", errors="replace")
                    source = "active_worker_log"
                except OSError:
                    raw_text = ""
                    source = "unavailable"

        safe_content = sanitize_log_text(raw_text, storage_dir=self._settings.storage_dir)
        return {
            "job_id": job_id,
            "attempt_number": target.attempt_number,
            "source": source,
            "truncated": truncated,
            "content": safe_content,
        }

    def prune_expired_events(self, *, retention_days: int = 30) -> int:
        cutoff = utc_now() - timedelta(days=max(1, int(retention_days)))
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            return repo.prune_old_events(cutoff)
