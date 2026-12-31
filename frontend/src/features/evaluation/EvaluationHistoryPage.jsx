import { useCallback, useEffect, useState } from "react";

import {
  buildEvaluationReportUrl,
  listModelEvaluations,
} from "../../services/evaluationApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../optimization/optimization.css";
import "../training/training.css";
import "./evaluation.css";

const PAGE_SIZE = 15;
const DEFAULT_API = { listModelEvaluations };

function fmt(v, d = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function EvaluationHistoryPage({ api = DEFAULT_API }) {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [problemFilter, setProblemFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadList = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.listModelEvaluations({
          problemType: problemFilter || null,
          evaluationSource: sourceFilter || null,
          status: statusFilter || null,
          limit: PAGE_SIZE,
          offset,
          signal,
        });
        if (!signal?.aborted) {
          setItems(res?.items || []);
          setTotal(res?.pagination?.total ?? (res?.items || []).length);
        }
      } catch (err) {
        if (err.name !== "AbortError") setError(err.message || "Failed to load evaluation history.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, offset, problemFilter, sourceFilter, statusFilter]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadList(controller.signal);
    return () => controller.abort();
  }, [loadList]);

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Model Evaluation History</h1>
          <p className="app-subtitle">
            Inspect persisted model evaluations, reopen diagnostic reports, and preserve immutable
            final held-out test records across runs.
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/evaluations/final" className="btn btn-primary btn-sm">
            + Run Final Evaluation
          </a>
          <a href="#/evaluations/compare" className="btn btn-secondary btn-sm">
            Compare Models
          </a>
          <a href="#/training" className="btn btn-secondary btn-sm">
            Training History
          </a>
          <a href="#/optimization" className="btn btn-secondary btn-sm">
            Optimization History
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

      <section className="card stack">
        <div className="eda-controls">
          <div className="eda-control-group">
            <label htmlFor="eval-hist-problem">Problem Type</label>
            <select
              id="eval-hist-problem"
              value={problemFilter}
              onChange={(e) => {
                setProblemFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All Problem Types</option>
              <option value="binary_classification">Binary Classification</option>
              <option value="multiclass_classification">Multiclass Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>
          <div className="eda-control-group">
            <label htmlFor="eval-hist-source">Evaluation Source</label>
            <select
              id="eval-hist-source"
              value={sourceFilter}
              onChange={(e) => {
                setSourceFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All Sources</option>
              <option value="held_out_test">Held-Out Test</option>
              <option value="validation_partition">Validation Partition</option>
              <option value="training_diagnostics">Training Diagnostics</option>
            </select>
          </div>
          <div className="eda-control-group">
            <label htmlFor="eval-hist-status">Status</label>
            <select
              id="eval-hist-status"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All Statuses</option>
              <option value="completed">Completed</option>
              <option value="running">Running</option>
              <option value="failed">Failed</option>
              <option value="interrupted">Interrupted</option>
            </select>
          </div>
        </div>

        {loading ? (
          <p className="muted">Loading evaluation history…</p>
        ) : items.length === 0 ? (
          <div className="eda-note-box">
            No model evaluations recorded yet.{" "}
            <a href="#/evaluations/final">Select a refitted model to evaluate</a>.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Evaluation</th>
                  <th>Experiment / Dataset</th>
                  <th>Model</th>
                  <th>Source</th>
                  <th>Primary Metric</th>
                  <th>Status</th>
                  <th>Config Ver</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((ev) => (
                  <tr key={ev.id}>
                    <td>
                      <strong>{ev.name}</strong>
                      {ev.is_immutable && (
                        <span className="format-pill" style={{ marginLeft: "0.35rem" }}>
                          Immutable
                        </span>
                      )}
                    </td>
                    <td>
                      <div>{ev.experiment_name || ev.experiment_id}</div>
                      <div className="muted" style={{ fontSize: "0.78rem" }}>
                        {ev.dataset_name || ev.dataset_id}
                      </div>
                    </td>
                    <td>
                      <strong>{ev.display_name}</strong>
                      <div className="muted" style={{ fontSize: "0.78rem" }}>
                        {ev.problem_type.replaceAll("_", " ")}
                      </div>
                    </td>
                    <td>
                      <span className={`format-pill eval-source-${ev.evaluation_source}`}>
                        {ev.evaluation_source.replaceAll("_", " ")}
                      </span>
                    </td>
                    <td>
                      {ev.primary_metric}: <strong>{fmt(ev.primary_metric_value)}</strong>
                    </td>
                    <td>
                      <span className={`format-pill train-status-${ev.status}`}>{ev.status}</span>
                    </td>
                    <td>v{ev.evaluation_config_version}</td>
                    <td>
                      <div className="train-tag-row">
                        <a
                          href={`#/evaluations/${encodeURIComponent(ev.id)}`}
                          className="btn btn-primary btn-sm"
                        >
                          Open
                        </a>
                        {ev.status === "completed" && (
                          <>
                            <a
                              href={buildEvaluationReportUrl(ev.id, "json")}
                              className="btn btn-secondary btn-sm"
                              download
                            >
                              JSON
                            </a>
                            <a
                              href={buildEvaluationReportUrl(ev.id, "html")}
                              className="btn btn-secondary btn-sm"
                              download
                            >
                              HTML
                            </a>
                          </>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {total > PAGE_SIZE && (
          <div className="pagination-controls">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset === 0}
              onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
            >
              Previous
            </button>
            <span className="muted">
              Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset + PAGE_SIZE >= total}
              onClick={() => setOffset((o) => o + PAGE_SIZE)}
            >
              Next
            </button>
          </div>
        )}
      </section>
    </main>
  );
}

export default EvaluationHistoryPage;
