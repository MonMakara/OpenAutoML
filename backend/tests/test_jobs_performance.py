"""Step 29 performance & scalability benchmarks for Unified Job Management (AML-110)."""

import os
from pathlib import Path
import platform
import statistics
import sys
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.scheduler import ResourceAwareJobScheduler, SchedulerPolicy
from app.main import create_app
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_unified_job_management_performance_benchmarks(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'perf_jobs.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    queue = PersistentJobQueue(db, max_queued_jobs=500)
    scheduler = ResourceAwareJobScheduler(
        db_manager=db,
        queue=queue,
        policy=SchedulerPolicy(
            max_running_jobs=50,
            max_total_cpu_workers=50,
            per_type_limits={jt.value: 50 for jt in JobType},
        ),
    )

    # 1. Submission latency across 50 jobs
    sub_latencies_ms: list[float] = []
    job_ids: list[str] = []
    for i in range(50):
        t0 = time.perf_counter()
        jid, _ = queue.enqueue(
            JobSubmissionSpec(
                job_type=JobType.REPORT_GENERATION,
                display_name=f"Perf Job {i}",
                entity_id=f"perf-ent-{i}",
            )
        )
        sub_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        job_ids.append(jid)

    # 2. Scheduler claim latency across 25 jobs
    claim_latencies_ms: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        ticket = scheduler.schedule_next()
        claim_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert ticket is not None

    # Mark remaining jobs completed + insert 200 more for large history pagination benchmark
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        for jid in job_ids:
            j = repo.get_job(jid)
            if j is not None:
                repo.update_job_fields(j, status=JobStatus.COMPLETED.value)
    for i in range(200):
        jid, _ = queue.enqueue(
            JobSubmissionSpec(
                job_type=JobType.REPORT_GENERATION,
                display_name=f"History Job {i}",
                entity_id=f"hist-ent-{i}",
            )
        )
        with db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            j = repo.get_job(jid)
            if j is not None:
                repo.update_job_fields(j, status=JobStatus.COMPLETED.value)

    scheduler.release_lease()

    # 3. Real subprocess startup + completion & concurrent API responsiveness
    app = create_app(settings)
    with TestClient(app) as client:
        t_worker_start = time.perf_counter()
        w_job_id, pid = app.state.unified_job_runtime.submit_job(
            JobSubmissionSpec(
                job_type=JobType.REPORT_GENERATION,
                display_name="Subprocess Bench Job",
                entity_id="bench-sub-1",
            )
        )
        assert pid > 0

        # Measure API responsiveness while worker subprocess is active
        api_health_ms: list[float] = []
        api_res_ms: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            assert client.get("/api/health").status_code == 200
            api_health_ms.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            assert client.get("/api/system/resources").status_code == 200
            api_res_ms.append((time.perf_counter() - t1) * 1000.0)

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            st = client.get(f"/api/jobs/{w_job_id}/status").json()["status"]
            if st == JobStatus.COMPLETED.value:
                break
            time.sleep(0.05)
        worker_total_ms = (time.perf_counter() - t_worker_start) * 1000.0
        assert (
            client.get(f"/api/jobs/{w_job_id}/status").json()["status"] == JobStatus.COMPLETED.value
        )

        # 4. Paginated large history query (251 jobs total)
        t_page = time.perf_counter()
        page_resp = client.get("/api/jobs", params={"limit": 20, "offset": 100})
        page_ms = (time.perf_counter() - t_page) * 1000.0
        assert page_resp.status_code == 200
        assert page_resp.json()["total"] >= 251
        assert len(page_resp.json()["items"]) == 20

    sub_mean = statistics.mean(sub_latencies_ms)
    claim_mean = statistics.mean(claim_latencies_ms)
    health_mean = statistics.mean(api_health_ms)
    res_mean = statistics.mean(api_res_ms)

    print(
        f"[M11 BENCH] env=Python {sys.version.split()[0]} / {platform.system()} {platform.machine()} / "
        f"{os.cpu_count()} CPUs | submit_mean={sub_mean:.2f}ms | claim_mean={claim_mean:.2f}ms | "
        f"worker_e2e={worker_total_ms:.1f}ms | api_health={health_mean:.2f}ms | "
        f"api_resources={res_mean:.2f}ms | history_page_251={page_ms:.2f}ms"
    )

    assert sub_mean < 250.0
    assert claim_mean < 250.0
    assert worker_total_ms < 10_000.0
    assert health_mean < 250.0
    assert page_ms < 500.0
