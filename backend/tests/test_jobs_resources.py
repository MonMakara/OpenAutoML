"""Step 8 unit tests for centralized execution resource limits and reservations (AML-110)."""

from app.jobs.models import JobResourceSpec, JobType
from app.jobs.resources import ExecutionResourceLimits, ResourceManager


def test_resource_manager_enforces_hard_caps_and_discloses_soft_limits() -> None:
    limits = ExecutionResourceLimits(
        max_concurrent_jobs=2,
        max_cpu_workers=2,
        blas_threads_per_worker=1,
        per_type_limits={JobType.TRAINING.value: 1, JobType.EVALUATION.value: 2},
    )
    rm = ResourceManager(limits=limits)

    env = rm.build_anti_nested_parallelism_env(requested_blas_threads=4)
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["NUMEXPR_NUM_THREADS"] == "1"

    spec = JobResourceSpec(cpu_workers=1, blas_threads=2, estimated_memory_mb=512)
    ok, reason = rm.can_accommodate(JobType.TRAINING.value, spec)
    assert ok is True and reason is None
    rm.reserve("job-1", JobType.TRAINING.value, spec)

    # 2nd training blocked by per-type limit=1, while evaluation allowed
    ok2, reason2 = rm.can_accommodate(JobType.TRAINING.value, spec)
    assert ok2 is False and reason2 is not None
    ok3, _ = rm.can_accommodate(JobType.EVALUATION.value, spec)
    assert ok3 is True
    rm.reserve("job-2", JobType.EVALUATION.value, spec)

    # Global limit=2 reached
    ok4, _ = rm.can_accommodate(JobType.EVALUATION.value, spec)
    assert ok4 is False

    snap = rm.snapshot()
    assert snap["configured_reservations"]["active_reserved_jobs"] == 2
    assert "soft advisory" in snap["soft_advisory_limits"]["enforcement_note"].lower()
    assert rm.release("job-1") is True
    assert rm.snapshot()["configured_reservations"]["active_reserved_jobs"] == 1
