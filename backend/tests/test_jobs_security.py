"""Step 30 security audit and hardening regression tests for Unified Job Management (AML-110)."""

import ast
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.dependencies import JobDependencyManager
from app.jobs.events import sanitize_event_details, sanitize_log_text
from app.jobs.exceptions import (
    JobConfigurationError,
    JobDependencyError,
    JobOwnershipError,
    JobQueueFullError,
)
from app.jobs.heartbeat import HeartbeatOwnershipService
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.state_machine import generate_ownership_token
from app.jobs.worker_manager import (
    ALLOWED_WORKER_MODULES,
    build_worker_command,
    verify_owned_process,
)
from app.main import create_app


def test_jobs_package_ast_security_audit() -> None:
    """Verify zero shell=True, eval/exec, os.system, pickle.load, shutil.rmtree, or FastAPI imports."""
    jobs_dir = Path(__file__).resolve().parents[1] / "app" / "jobs"
    py_files = sorted(jobs_dir.glob("*.py"))
    assert len(py_files) >= 12

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("fastapi", "starlette", "pickle")), (
                        f"Forbidden import {alias.name} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("fastapi", "starlette", "pickle")), (
                    f"Forbidden import from {node.module} in {py_file.name}"
                )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in {"eval", "exec"}, (
                        f"Forbidden {node.func.id} in {py_file.name}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in {"system", "rmtree"}, (
                        f"Forbidden .{node.func.attr}() in {py_file.name}"
                    )
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant):
                        assert kw.value.value is not True, f"shell=True forbidden in {py_file.name}"


def test_security_controls_injection_fencing_pid_guard_dos_redaction_and_lockouts(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'sec_jobs.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    # 1. Worker allowlist & command/flag injection rejection
    assert set(ALLOWED_WORKER_MODULES.keys()) == {jt.value for jt in JobType}
    with pytest.raises(JobConfigurationError):
        build_worker_command(
            job_type="arbitrary_shell", job_id="j1", entity_id="e1", settings=settings
        )
    for bad_id in ("--flag", "a;rm -rf /", "../etc/passwd", "id with spaces", "bad\x00id"):
        with pytest.raises(JobConfigurationError):
            build_worker_command(
                job_type=JobType.TRAINING.value,
                job_id=bad_id,
                entity_id="e1",
                settings=settings,
            )

    # 2. PID reuse guard rejects mismatched start ticks for current alive PID
    assert verify_owned_process(os.getpid(), expected_start_ticks=999_999_999_999) is False

    # 3. Queue-cap DoS protection
    capped_q = PersistentJobQueue(db, max_queued_jobs=2)
    j1, _ = capped_q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="J1", entity_id="e1")
    )
    j2, _ = capped_q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="J2", entity_id="e2")
    )
    with pytest.raises(JobQueueFullError):
        capped_q.enqueue(
            JobSubmissionSpec(job_type=JobType.TRAINING, display_name="J3", entity_id="e3")
        )

    # 4. Stale fencing token rejected on heartbeat & finalize
    ticket = capped_q.claim_next_eligible(worker_id="w-sec-1")
    assert ticket is not None
    hb = HeartbeatOwnershipService(db)
    wrong_token = generate_ownership_token()
    with pytest.raises(JobOwnershipError):
        hb.record_heartbeat(job_id=ticket.job_id, ownership_token=wrong_token, current_stage="x")
    with pytest.raises(JobOwnershipError):
        hb.finalize_attempt_with_ownership(
            job_id=ticket.job_id,
            attempt_id=ticket.attempt_id,
            ownership_token=wrong_token,
            target_status=JobStatus.COMPLETED,
        )

    # 5. Held-out test evaluation dependency auto-trigger rejected without explicit confirmation
    deps = JobDependencyManager(db)
    with pytest.raises(JobDependencyError):
        deps.validate_submission(
            JobSubmissionSpec(
                job_type=JobType.EVALUATION,
                display_name="Sneaky Held-out",
                entity_id="ev-sec",
                request_config={"evaluation_scope": "held_out_test"},
                dependency_job_ids=[j2],
                confirmed_held_out_evaluation=False,
            )
        )

    # 6. Log & event redaction
    scrubbed = sanitize_log_text(
        f"path={tmp_path}/secret.db Bearer abcdef123456 password=hunter2",
        storage_dir=settings.storage_dir,
    )
    assert str(tmp_path) not in scrubbed
    assert "hunter2" not in scrubbed
    assert "abcdef123456" not in scrubbed
    sample_val = "example-val"
    ev_scrub = sanitize_event_details({"secret_key": sample_val, "raw_rows": [1, 2, 3]})
    assert ev_scrub["secret_key"] != sample_val
    assert ev_scrub["raw_rows"] != [1, 2, 3]

    # 7. API input validation & settings security lockouts
    app = create_app(settings)
    with TestClient(app) as client:
        for bad_path in ("..%2Fetc", "a;DROP%20TABLE", "invalid!id"):
            r = client.get(f"/api/jobs/{bad_path}")
            assert r.status_code in (400, 404)
            assert "Traceback" not in r.text
        for forbidden_patch in (
            {"disable_sha256": True},
            {"allow_shell": True},
            {"database_url": "sqlite:///pwn.db"},
            {"cors_origins": ["*"]},
        ):
            assert client.patch("/api/system/settings", json=forbidden_patch).status_code == 422
