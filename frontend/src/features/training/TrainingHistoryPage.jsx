import { useCallback, useEffect, useState } from "react";

import { listTrainingRuns } from "../../services/trainingApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "./training.css";

const PAGE_SIZE = 15;
const DEFAULT_API = { listTrainingRuns };

function TrainingHistoryPage({ api = DEFAULT_API }) {
  const [runs, setRuns] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [problemTypeFilter, setProblemTypeFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadRuns = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.listTrainingRuns({
          problemType: problemTypeFilter || null,
          status: statusFilter || null,
          limit: PAGE_SIZE,
          offset,
          signal,
        });
        if (!signal?.aborted) {
          setRuns(res.items || []);
          setTotal(res.pagination?.total ?? (res.items || []).length);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load training run history.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, offset, problemTypeFilter, statusFilter]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadRuns(controller.signal);
    return () => controller.abort();
  }, [loadRuns]);

  const distinctProblemTypes = new Set(runs.map((r) => r.problem_type).filter(Boolean));
  const distinctSplitIds = new Set(runs.map((r) => r.split_id).filter(Boolean));
  const distinctMetrics = new Set(runs.map((r) => r.primary_metric).filter(Boolean));

  const hasMixedProblemTypes = distinctProblemTypes.size > 1;
  const hasMixedSplits = distinctSplitIds.size > 1;
  const hasMixedMetrics = !hasMixedProblemTypes && distinctMetrics.size > 1;

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Supervised Training History</h1>
          <p className="app-subtitle">
            Review persisted classification and regression training runs, inspect validation
            results, or launch a new run without overwriting previous history.
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/training/new" className="btn btn-primary btn-sm">
            + New Training Run
          </a>
          <a href="#/optimization" className="btn btn-secondary btn-sm">
            Optimization History
          </a>
          <a href="#/experiments" className="btn btn-secondary btn-sm">
            Experiments
          </a>
          <a href="#/" className="btn btn-secondary btn-sm">
            Dashboard
          </a>
        </div>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}

      {hasMixedProblemTypes && (
        <div className="eda-warning-box" role="note">
          These training runs span different problem types (classification and regression).
          Classification scores and regression error metrics are not comparable and are never ranked
          against each other. Filter by problem type to compare like-for-like runs.
        </div>
      )}

      {hasMixedSplits && (
        <div className="eda-warning-box" role="note">
          These training runs reference different dataset split IDs. Comparing validation metrics
          directly across incompatible dataset splits can be misleading.
        </div>
      )}

      {hasMixedMetrics && (
        <div className="eda-note-box" role="note">
          Visible runs optimize different primary validation metrics. Compare scores only when both
          dataset split and primary metric match.
        </div>
      )}

      <section className="card stack">
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-end",
            flexWrap: "wrap",
            gap: "0.75rem",
          }}
        >
          <h2>Saved Runs ({total})</h2>
          <div className="eda-controls">
            <div className="eda-control-group">
              <label htmlFor="hist-problem-filter">Problem Type</label>
              <select
                id="hist-problem-filter"
                value={problemTypeFilter}
                onChange={(e) => {
                  setOffset(0);
                  setProblemTypeFilter(e.target.value);
                }}
              >
                <option value="">All problem types</option>
                <option value="binary_classification">Binary classification</option>
                <option value="multiclass_classification">Multiclass classification</option>
                <option value="regression">Regression</option>
              </select>
            </div>
            <div className="eda-control-group">
              <label htmlFor="hist-status-filter">Status</label>
              <select
                id="hist-status-filter"
                value={statusFilter}
                onChange={(e) => {
                  setOffset(0);
                  setStatusFilter(e.target.value);
                }}
              >
                <option value="">All statuses</option>
                <option value="completed">Completed</option>
                <option value="partially_completed">Partially completed</option>
                <option value="running">Running</option>
                <option value="failed">Failed</option>
                <option value="cancelled">Cancelled</option>
                <option value="interrupted">Interrupted</option>
              </select>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => loadRuns()}
            >
              Refresh
            </button>
          </div>
        </div>

        {loading ? (
          <p className="muted">Loading training history…</p>
        ) : runs.length === 0 ? (
          <div className="eda-note-box">
            No matching training runs recorded yet.{" "}
            <a href="#/training/new">Start a classification or regression run</a>.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Run Name</th>
                  <th scope="col">Problem Type</th>
                  <th scope="col">Experiment / Dataset</th>
                  <th scope="col">Status</th>
                  <th scope="col">Models</th>
                  <th scope="col">Primary Metric</th>
                  <th scope="col">Top Candidate</th>
                  <th scope="col">Split ID</th>
                  <th scope="col">Duration</th>
                  <th scope="col">Started</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.id}>
                    <td>
                      <strong>{run.name}</strong>
                    </td>
                    <td>
                      <span className="format-pill">
                        {run.problem_type.replaceAll("_", " ")}
                      </span>
                    </td>
                    <td>
                      <div>{run.experiment_name || run.experiment_id}</div>
                      <small className="muted">
                        {run.dataset_display_name || run.dataset_id}
                      </small>
                    </td>
                    <td>
                      <span className={`status-pill train-status-${run.status}`}>
                        {run.status.replaceAll("_", " ")}
                      </span>
                    </td>
                    <td>
                      {run.completed_candidates}/{run.total_candidates}
                    </td>
                    <td>{run.primary_metric}</td>
                    <td>
                      {run.top_eligible_label ? (
                        <>
                          {run.top_eligible_label}
                          {run.top_eligible_score !== null &&
                            run.top_eligible_score !== undefined &&
                            ` (${Number(run.top_eligible_score).toFixed(4)})`}
                        </>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>
                      <code>{String(run.split_id || "").slice(0, 8)}</code>
                    </td>
                    <td>
                      {run.duration_seconds !== null && run.duration_seconds !== undefined
                        ? `${Number(run.duration_seconds).toFixed(2)}s`
                        : "—"}
                    </td>
                    <td>
                      {run.started_at
                        ? new Date(run.started_at).toLocaleString()
                        : new Date(run.created_at).toLocaleString()}
                    </td>
                    <td>
                      <div className="prep-step-actions">
                        <a
                          href={`#/training/${encodeURIComponent(run.id)}`}
                          className="btn btn-primary btn-sm"
                        >
                          Open
                        </a>
                        <a
                          href={`#/training/new?experimentId=${encodeURIComponent(run.experiment_id)}`}
                          className="btn btn-secondary btn-sm"
                        >
                          New Run
                        </a>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {total > PAGE_SIZE && (
          <div className="exp-wizard-nav">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset === 0}
              onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
            >
              ← Previous
            </button>
            <span className="muted">
              Showing {offset + 1}–{Math.min(offset + runs.length, total)} of {total}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset + PAGE_SIZE >= total}
              onClick={() => setOffset((o) => o + PAGE_SIZE)}
            >
              Next →
            </button>
          </div>
        )}
      </section>
    </main>
  );
}

export default TrainingHistoryPage;
