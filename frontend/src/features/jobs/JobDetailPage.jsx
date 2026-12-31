import { useCallback, useEffect, useState } from "react";

import {
  cancelJob,
  fetchJobDetail,
  fetchJobEvents,
  fetchJobLogs,
  fetchJobStatus,
  resumeJob,
  retryJob,
} from "../../services/jobsApi.js";
import "./jobs.css";

const ACTIVE_STATUSES = new Set(["pending", "queued", "blocked", "running", "cancelling"]);
const CANCELLABLE_STATUSES = new Set(["pending", "queued", "blocked", "running"]);

function resolveWorkloadHref(job) {
  if (!job) return null;
  if (job.job_type === "training") return `#/training/${encodeURIComponent(job.entity_id)}`;
  if (job.job_type === "optimization") return `#/optimization/${encodeURIComponent(job.entity_id)}`;
  if (job.job_type === "evaluation") return `#/evaluations/${encodeURIComponent(job.entity_id)}`;
  if (job.job_type === "explainability") return "#/explainability";
  return null;
}

function fmtTime(ts) {
  if (!ts) return "—";
  try {
    return new Date(ts).toLocaleString();
  } catch {
    return String(ts);
  }
}

function JobDetailPage({ jobId }) {
  const [detail, setDetail] = useState(null);
  const [statusInfo, setStatusInfo] = useState(null);
  const [events, setEvents] = useState([]);
  const [eventsTotal, setEventsTotal] = useState(0);
  const [logs, setLogs] = useState(null);
  const [selectedAttempt, setSelectedAttempt] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [actionMsg, setActionMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const loadAll = useCallback(
    async (signal) => {
      try {
        const [det, st, ev, lg] = await Promise.all([
          fetchJobDetail(jobId, { signal }),
          fetchJobStatus(jobId, { signal }),
          fetchJobEvents(jobId, { limit: 100, offset: 0 }, { signal }),
          fetchJobLogs(
            jobId,
            selectedAttempt ? { attempt_number: selectedAttempt } : {},
            { signal }
          ),
        ]);
        setDetail(det);
        setStatusInfo(st);
        setEvents(ev.items || []);
        setEventsTotal(ev.total || 0);
        setLogs(lg);
        setError("");
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load job details.");
      } finally {
        setLoading(false);
      }
    },
    [jobId, selectedAttempt]
  );

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    loadAll(controller.signal);
    return () => controller.abort();
  }, [loadAll]);

  const jobStatus = statusInfo?.status || detail?.job?.status || "";
  const isActive = ACTIVE_STATUSES.has(jobStatus);

  useEffect(() => {
    if (!isActive) return undefined;
    const timer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      loadAll();
    }, 2500);
    return () => clearInterval(timer);
  }, [isActive, loadAll]);

  async function handleAction(fn, label) {
    setBusy(true);
    setActionMsg("");
    setError("");
    try {
      const res = await fn(jobId);
      setActionMsg(`${label}: ${res.message || res.status}`);
      await loadAll();
    } catch (err) {
      setError(err.message || `Failed to ${label.toLowerCase()} job.`);
    } finally {
      setBusy(false);
    }
  }

  const job = detail?.job;
  const attempts = detail?.attempts || [];
  const deps = detail?.dependencies || {};
  const retryElig = detail?.retry_eligibility || {};
  const resumeElig = detail?.resume_eligibility || {};
  const liveness = statusInfo?.liveness || {};
  const workloadHref = resolveWorkloadHref(job);

  const canCancel = job && CANCELLABLE_STATUSES.has(job.status);
  const canRetry = Boolean(retryElig.eligible);
  const canResume = Boolean(resumeElig.eligible) && resumeElig.capability === "continuation_from_completed_units";

  const progressText =
    job &&
    typeof job.progress_current === "number" &&
    typeof job.progress_total === "number" &&
    job.progress_total > 0
      ? `${job.progress_current} / ${job.progress_total} completed units`
      : `Stage: ${job?.current_stage || job?.status || "unknown"} (indeterminate)`;

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">{job?.display_name || `Job ${jobId}`}</h1>
          <p className="app-subtitle">
            {job ? `${job.job_type} · Entity ${job.entity_id}` : "Background execution monitor"}
          </p>
        </div>
        <div className="eda-header-actions">
          {workloadHref && (
            <a href={workloadHref} className="btn btn-primary btn-sm">
              Open Workload View
            </a>
          )}
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadAll()}>
            Refresh
          </button>
          <a href="#/jobs" className="btn btn-secondary btn-sm">
            Job Center
          </a>
        </div>
      </header>

      {error && (
        <p className="error-text" role="alert">
          {error}
        </p>
      )}
      {actionMsg && (
        <p className="muted" role="status">
          {actionMsg}
        </p>
      )}

      {loading && !detail ? (
        <section className="card">
          <p className="muted">Loading job execution details...</p>
        </section>
      ) : !job ? (
        <section className="card">
          <p className="muted">Job record unavailable.</p>
        </section>
      ) : (
        <>
          <section className="card">
            <div className="jobs-toolbar">
              <div>
                <span className={`job-status-pill job-status-${job.status}`}>
                  {job.status.replace(/_/g, " ")}
                </span>{" "}
                <strong style={{ marginLeft: "0.5rem" }}>{progressText}</strong>
              </div>
              <div className="jobs-actions-cell">
                {canCancel && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={busy}
                    onClick={() => handleAction(cancelJob, "Cancel")}
                  >
                    Cancel Job
                  </button>
                )}
                {canRetry && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={busy}
                    onClick={() => handleAction(retryJob, "Retry")}
                  >
                    Retry Job
                  </button>
                )}
                {canResume && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={busy}
                    onClick={() => handleAction(resumeJob, "Resume")}
                  >
                    Resume Remaining Units
                  </button>
                )}
              </div>
            </div>

            {job.error_message && (
              <p className="error-text" role="alert">
                Error ({job.error_code || "failed"}): {job.error_message}
              </p>
            )}
            {job.blocked_reason && (
              <p className="muted">
                <strong>Blocked:</strong> {job.blocked_reason}
              </p>
            )}

            <div className="jobs-kpi-grid" style={{ marginTop: "0.75rem" }}>
              <div className="jobs-kpi-card">
                <div className="jobs-kpi-label">Worker Liveness</div>
                <div className="jobs-kpi-value" style={{ fontSize: "1.05rem" }}>
                  {liveness.state || "unknown"}
                </div>
                <div className="muted" style={{ fontSize: "0.78rem" }}>
                  PID: {liveness.worker_pid ?? "—"} · Attempt #{job.attempt_number}
                </div>
              </div>
              <div className="jobs-kpi-card">
                <div className="jobs-kpi-label">Created / Started</div>
                <div style={{ fontSize: "0.85rem", marginTop: "0.25rem" }}>
                  {fmtTime(job.created_at)}
                  <br />
                  {fmtTime(job.started_at)}
                </div>
              </div>
              <div className="jobs-kpi-card">
                <div className="jobs-kpi-label">Last Heartbeat / Completed</div>
                <div style={{ fontSize: "0.85rem", marginTop: "0.25rem" }}>
                  {fmtTime(job.last_heartbeat_at)}
                  <br />
                  {fmtTime(job.completed_at)}
                </div>
              </div>
              <div className="jobs-kpi-card">
                <div className="jobs-kpi-label">Resume Capability</div>
                <div style={{ fontSize: "0.85rem", marginTop: "0.25rem" }}>
                  <code>{resumeElig.capability || job.resume_capability}</code>
                </div>
                {resumeElig.disclosure && (
                  <div className="muted" style={{ fontSize: "0.75rem", marginTop: "0.2rem" }}>
                    {resumeElig.disclosure}
                  </div>
                )}
              </div>
            </div>
          </section>

          {(deps.upstream?.length > 0 || deps.downstream?.length > 0) && (
            <section className="card">
              <h2>Job Dependencies</h2>
              <p className="muted" style={{ fontSize: "0.85rem" }}>
                Upstream prerequisites: {deps.upstream?.length || 0} · Downstream dependents:{" "}
                {deps.downstream?.length || 0} · Satisfied: {deps.satisfied ? "Yes" : "No"}
              </p>
            </section>
          )}

          <section className="card">
            <h2>Execution Attempts ({attempts.length})</h2>
            {attempts.length === 0 ? (
              <p className="muted">No worker execution attempts recorded yet.</p>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Attempt</th>
                      <th>Status</th>
                      <th>Worker ID</th>
                      <th>PID</th>
                      <th>Exit Code</th>
                      <th>Duration</th>
                      <th>Logs</th>
                    </tr>
                  </thead>
                  <tbody>
                    {attempts.map((att) => (
                      <tr key={att.id}>
                        <td>#{att.attempt_number}</td>
                        <td>
                          <span className={`job-status-pill job-status-${att.status}`}>
                            {att.status}
                          </span>
                        </td>
                        <td>{att.worker_id || "—"}</td>
                        <td>{att.worker_pid ?? "—"}</td>
                        <td>{att.exit_code ?? "—"}</td>
                        <td>
                          {typeof att.duration_seconds === "number"
                            ? `${att.duration_seconds.toFixed(2)}s`
                            : "—"}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => setSelectedAttempt(att.attempt_number)}
                          >
                            View Log
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="card">
            <h2>Structured Lifecycle Events ({eventsTotal})</h2>
            {events.length === 0 ? (
              <p className="muted">No lifecycle events recorded.</p>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Timestamp</th>
                      <th>Event</th>
                      <th>Severity</th>
                      <th>Message</th>
                    </tr>
                  </thead>
                  <tbody>
                    {events.map((ev) => (
                      <tr key={ev.id}>
                        <td>{fmtTime(ev.created_at)}</td>
                        <td>
                          <code>{ev.event_type}</code>
                        </td>
                        <td>{ev.severity}</td>
                        <td>{ev.message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="card">
            <h2>
              Redacted Worker Logs
              {logs?.attempt_number ? ` (Attempt #${logs.attempt_number})` : ""}
            </h2>
            <p className="muted" style={{ fontSize: "0.8rem" }}>
              Source: <code>{logs?.source || "none"}</code>
              {logs?.truncated ? " · Truncated to safe display limit." : ""}
            </p>
            <pre className="jobs-log-viewer">
              {logs?.content?.trim() ? logs.content : "No worker output recorded for this attempt."}
            </pre>
          </section>
        </>
      )}
    </main>
  );
}

export default JobDetailPage;
