import { useCallback, useEffect, useState } from "react";

import { cancelJob, fetchJobs, resumeJob, retryJob } from "../../services/jobsApi.js";
import "./jobs.css";

const STATUS_TABS = [
  { id: "", label: "All" },
  { id: "running", label: "Running" },
  { id: "queued", label: "Queued" },
  { id: "completed", label: "Completed" },
  { id: "failed", label: "Failed" },
  { id: "cancelled", label: "Cancelled" },
  { id: "interrupted", label: "Interrupted" },
];

const JOB_TYPES = [
  { id: "", label: "All Workload Types" },
  { id: "training", label: "Training" },
  { id: "optimization", label: "Optimization" },
  { id: "evaluation", label: "Evaluation" },
  { id: "explainability", label: "Explainability" },
  { id: "refit", label: "Model Refit" },
  { id: "report_generation", label: "Report Generation" },
];

const CANCELLABLE_STATUSES = new Set(["pending", "queued", "blocked", "running"]);
const ACTIVE_STATUSES = new Set(["pending", "queued", "blocked", "running", "cancelling"]);
const RESUMABLE_STATUSES = new Set(["interrupted", "cancelled", "partially_completed"]);

function getWorkloadRoute(job) {
  if (job.job_type === "training") return `#/training/${encodeURIComponent(job.entity_id)}`;
  if (job.job_type === "optimization") return `#/optimization/${encodeURIComponent(job.entity_id)}`;
  if (job.job_type === "evaluation") return `#/evaluations/${encodeURIComponent(job.entity_id)}`;
  if (job.job_type === "explainability") return "#/explainability";
  return null;
}

function formatProgress(job) {
  if (
    typeof job.progress_current === "number" &&
    typeof job.progress_total === "number" &&
    job.progress_total > 0
  ) {
    return `${job.progress_current} / ${job.progress_total}`;
  }
  if (job.current_stage) {
    return job.current_stage;
  }
  return job.status;
}

function formatDuration(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = (seconds % 60).toFixed(0);
  return `${mins}m ${rem}s`;
}

function JobCenterPage() {
  const [jobs, setJobs] = useState([]);
  const [counts, setCounts] = useState({});
  const [total, setTotal] = useState(0);
  const [statusFilter, setStatusFilter] = useState("");
  const [typeFilter, setTypeFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [busyJobId, setBusyJobId] = useState(null);

  const loadJobs = useCallback(
    async (signal) => {
      try {
        const res = await fetchJobs(
          {
            status: statusFilter || undefined,
            job_type: typeFilter || undefined,
            limit: 50,
            offset: 0,
          },
          { signal }
        );
        setJobs(res.items || []);
        setCounts(res.counts_by_status || {});
        setTotal(res.total || 0);
        setError("");
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load background jobs.");
      } finally {
        setLoading(false);
      }
    },
    [statusFilter, typeFilter]
  );

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    loadJobs(controller.signal);
    return () => controller.abort();
  }, [loadJobs]);

  const hasActiveJobs = jobs.some((j) => ACTIVE_STATUSES.has(j.status)) ||
    (counts.running || 0) > 0 ||
    (counts.queued || 0) > 0 ||
    (counts.cancelling || 0) > 0;

  useEffect(() => {
    if (!hasActiveJobs) return undefined;
    const timer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      loadJobs();
    }, 3000);
    return () => clearInterval(timer);
  }, [hasActiveJobs, loadJobs]);

  async function handleAction(jobId, actionFn, label) {
    setBusyJobId(jobId);
    setActionMessage("");
    setError("");
    try {
      const res = await actionFn(jobId);
      setActionMessage(`${label}: ${res.message || res.status}`);
      await loadJobs();
    } catch (err) {
      setError(err.message || `Failed to ${label.toLowerCase()} job.`);
    } finally {
      setBusyJobId(null);
    }
  }

  const runningCount = (counts.running || 0) + (counts.cancelling || 0);
  const queuedCount = (counts.queued || 0) + (counts.pending || 0) + (counts.blocked || 0);
  const completedCount = (counts.completed || 0) + (counts.partially_completed || 0);
  const failedCount = (counts.failed || 0) + (counts.timed_out || 0);

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Job Center</h1>
          <p className="app-subtitle">
            Unified local background execution across training, optimization, evaluation, and explainability
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/system/resources" className="btn btn-secondary btn-sm">
            System Resources
          </a>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadJobs()}>
            Refresh
          </button>
          <a href="#/" className="btn btn-primary btn-sm">
            Dashboard
          </a>
        </div>
      </header>

      <section className="jobs-kpi-grid" aria-label="Job overview counters">
        <div className="jobs-kpi-card">
          <div className="jobs-kpi-label">Running</div>
          <div className="jobs-kpi-value">{runningCount}</div>
        </div>
        <div className="jobs-kpi-card">
          <div className="jobs-kpi-label">Queued / Blocked</div>
          <div className="jobs-kpi-value">{queuedCount}</div>
        </div>
        <div className="jobs-kpi-card">
          <div className="jobs-kpi-label">Completed</div>
          <div className="jobs-kpi-value">{completedCount}</div>
        </div>
        <div className="jobs-kpi-card">
          <div className="jobs-kpi-label">Failed / Timed Out</div>
          <div className="jobs-kpi-value">{failedCount}</div>
        </div>
        <div className="jobs-kpi-card">
          <div className="jobs-kpi-label">Interrupted</div>
          <div className="jobs-kpi-value">{counts.interrupted || 0}</div>
        </div>
      </section>

      <section className="card">
        <div className="jobs-toolbar">
          <div className="jobs-tabs" role="tablist" aria-label="Filter jobs by status">
            {STATUS_TABS.map((tab) => (
              <button
                key={tab.id || "all"}
                type="button"
                role="tab"
                aria-selected={statusFilter === tab.id}
                className={`jobs-tab${statusFilter === tab.id ? " active" : ""}`}
                onClick={() => setStatusFilter(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <label>
            <span className="sr-only">Workload Type</span>
            <select
              aria-label="Filter by workload type"
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
            >
              {JOB_TYPES.map((t) => (
                <option key={t.id || "all"} value={t.id}>
                  {t.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        {actionMessage && (
          <p className="muted" role="status">
            {actionMessage}
          </p>
        )}
        {error && (
          <p className="error-text" role="alert">
            {error}
          </p>
        )}

        {loading ? (
          <p className="muted">Loading background jobs...</p>
        ) : jobs.length === 0 ? (
          <p className="muted">
            No background jobs match the selected filters. Start a training, optimization, evaluation,
            or explainability run to monitor execution here.
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Job</th>
                  <th>Workload</th>
                  <th>Status</th>
                  <th>Stage / Progress</th>
                  <th>Attempt</th>
                  <th>Duration</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => {
                  const canCancel = CANCELLABLE_STATUSES.has(job.status);
                  const canRetry = Boolean(job.retry_eligible);
                  const canResume =
                    job.resume_capability === "continuation_from_completed_units" &&
                    RESUMABLE_STATUSES.has(job.status);
                  const workloadHref = getWorkloadRoute(job);
                  return (
                    <tr key={job.id}>
                      <td>
                        <a href={`#/jobs/${encodeURIComponent(job.id)}`}>
                          <strong>{job.display_name}</strong>
                        </a>
                        {job.blocked_reason && (
                          <div className="muted" style={{ fontSize: "0.78rem" }}>
                            {job.blocked_reason}
                          </div>
                        )}
                      </td>
                      <td>{job.job_type}</td>
                      <td>
                        <span className={`job-status-pill job-status-${job.status}`}>
                          {job.status.replace(/_/g, " ")}
                        </span>
                      </td>
                      <td>{formatProgress(job)}</td>
                      <td>#{job.attempt_number}</td>
                      <td>{formatDuration(job.duration_seconds)}</td>
                      <td className="jobs-actions-cell">
                        <a
                          href={`#/jobs/${encodeURIComponent(job.id)}`}
                          className="btn btn-secondary btn-sm"
                        >
                          Inspect
                        </a>
                        {workloadHref && (
                          <a href={workloadHref} className="btn btn-secondary btn-sm">
                            Open Result
                          </a>
                        )}
                        {canCancel && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={busyJobId === job.id}
                            onClick={() => handleAction(job.id, cancelJob, "Cancel")}
                          >
                            Cancel
                          </button>
                        )}
                        {canRetry && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={busyJobId === job.id}
                            onClick={() => handleAction(job.id, retryJob, "Retry")}
                          >
                            Retry
                          </button>
                        )}
                        {canResume && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={busyJobId === job.id}
                            onClick={() => handleAction(job.id, resumeJob, "Resume")}
                          >
                            Resume
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        <p className="muted" style={{ marginTop: "0.75rem", fontSize: "0.82rem" }}>
          Showing {jobs.length} of {total} recorded job(s). Progress counts reflect verified workload
          units only; no estimated time remaining is fabricated.
        </p>
      </section>
    </main>
  );
}

export default JobCenterPage;
