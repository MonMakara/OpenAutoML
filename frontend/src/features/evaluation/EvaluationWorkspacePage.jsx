import { useCallback, useEffect, useRef, useState } from "react";

import {
  buildEvaluationReportUrl,
  cancelModelEvaluation,
  fetchEvaluationDiagnostics,
  fetchEvaluationMetrics,
  fetchEvaluationStatus,
  fetchModelEvaluation,
} from "../../services/evaluationApi.js";
import ClassificationEvaluationDashboard from "./ClassificationEvaluationDashboard.jsx";
import RegressionEvaluationDashboard from "./RegressionEvaluationDashboard.jsx";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../optimization/optimization.css";
import "../training/training.css";
import "./evaluation.css";

const TERMINAL_STATUSES = new Set(["completed", "failed", "cancelled", "interrupted"]);

const DEFAULT_API = {
  fetchModelEvaluation,
  fetchEvaluationStatus,
  fetchEvaluationMetrics,
  fetchEvaluationDiagnostics,
  cancelModelEvaluation,
};

function fmtNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function EvaluationWorkspacePage({
  evaluationId,
  api = DEFAULT_API,
  pollIntervalMs = 1500,
  renderClassificationDashboard = null,
  renderRegressionDashboard = null,
}) {
  const [detail, setDetail] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [diagnosticsData, setDiagnosticsData] = useState(null);
  const [activeTab, setActiveTab] = useState("overview");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [busyCancel, setBusyCancel] = useState(false);
  const pollRef = useRef(null);

  const loadCompletedPayloads = useCallback(
    async (signal) => {
      const [mRes, dRes] = await Promise.all([
        api.fetchEvaluationMetrics(evaluationId, { signal }),
        api.fetchEvaluationDiagnostics(evaluationId, { signal }),
      ]);
      if (!signal?.aborted) {
        setMetricsData(mRes);
        setDiagnosticsData(dRes);
      }
    },
    [api, evaluationId]
  );

  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;

    async function loadInit() {
      setLoading(true);
      setError("");
      try {
        const d = await api.fetchModelEvaluation(evaluationId, { signal: controller.signal });
        if (cancelled) return;
        setDetail(d);
        if (d.status === "completed") {
          await loadCompletedPayloads(controller.signal);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load model evaluation.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    loadInit();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [api, evaluationId, loadCompletedPayloads]);

  const status = detail?.status || "pending";
  const isTerminal = TERMINAL_STATUSES.has(status);

  useEffect(() => {
    if (loading || !detail || isTerminal) {
      if (pollRef.current) clearInterval(pollRef.current);
      return undefined;
    }
    const controller = new AbortController();
    let inFlight = false;
    const tick = async () => {
      if (inFlight || controller.signal.aborted) return;
      inFlight = true;
      try {
        const st = await api.fetchEvaluationStatus(evaluationId, { signal: controller.signal });
        if (controller.signal.aborted) return;
        if (TERMINAL_STATUSES.has(st.status)) {
          if (pollRef.current) clearInterval(pollRef.current);
          const refreshed = await api.fetchModelEvaluation(evaluationId, {
            signal: controller.signal,
          });
          if (!controller.signal.aborted) {
            setDetail(refreshed);
            if (refreshed.status === "completed") {
              await loadCompletedPayloads(controller.signal);
            }
          }
        } else {
          setDetail((prev) => (prev ? { ...prev, status: st.status } : prev));
        }
      } catch {
        // Retry silently on transient poll errors.
      } finally {
        inFlight = false;
      }
    };
    pollRef.current = setInterval(tick, pollIntervalMs);
    return () => {
      controller.abort();
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, [api, detail, evaluationId, isTerminal, loadCompletedPayloads, loading, pollIntervalMs]);

  const handleCancel = async () => {
    setBusyCancel(true);
    try {
      const resp = await api.cancelModelEvaluation(evaluationId);
      setDetail((prev) => (prev ? { ...prev, status: resp.status } : prev));
    } catch (err) {
      setError(err.message || "Could not cancel evaluation.");
    } finally {
      setBusyCancel(false);
    }
  };

  const isRegression = detail?.problem_type === "regression";
  const generalization = diagnosticsData?.generalization || null;
  const uncertainty = diagnosticsData?.uncertainty || null;
  const baselineComp = diagnosticsData?.baseline_comparison || null;

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">{detail ? detail.name : "Model Evaluation Workspace"}</h1>
          <p className="app-subtitle">
            {detail
              ? `${detail.display_name} · ${detail.problem_type.replaceAll("_", " ")} · Source: ${detail.evaluation_source.replaceAll("_", " ")}`
              : `Evaluation ID: ${evaluationId}`}
          </p>
          {detail?.status === "completed" && detail?.artifact_id && (
            <p style={{ marginTop: "0.4rem" }}>
              <a
                href={`#/explainability?evaluationId=${encodeURIComponent(detail.id)}&artifactId=${encodeURIComponent(detail.artifact_id)}`}
                className="btn btn-secondary btn-sm"
              >
                Explain Selected Model (XAI)
              </a>
            </p>
          )}
        </div>
        <div className="eda-header-actions">
          {!isTerminal && (
            <button
              type="button"
              className="btn btn-danger btn-sm"
              disabled={busyCancel}
              onClick={handleCancel}
            >
              Cancel Evaluation
            </button>
          )}
          <a href="#/evaluations/compare" className="btn btn-secondary btn-sm">
            Compare Models
          </a>
          <a href="#/evaluations/final" className="btn btn-secondary btn-sm">
            Final Test Review
          </a>
          <a href="#/evaluations" className="btn btn-secondary btn-sm">
            Evaluation History
          </a>
        </div>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}

      {loading ? (
        <section className="card">
          <p className="muted">Loading model evaluation…</p>
        </section>
      ) : detail ? (
        <div className="stack">
          <section className="card stack">
            <div className="opt-param-header">
              <div className="train-tag-row">
                <span className={`format-pill eval-source-${detail.evaluation_source}`}>
                  Evaluation Source: {detail.evaluation_source.replaceAll("_", " ")}
                </span>
                <span className={`format-pill train-status-${detail.status}`}>
                  {detail.status}
                </span>
                {detail.is_immutable && (
                  <span className="format-pill">Immutable Final Record</span>
                )}
              </div>
              {detail.status === "completed" && (
                <div className="train-tag-row">
                  <a
                    href={buildEvaluationReportUrl(detail.id, "json")}
                    className="btn btn-secondary btn-sm"
                    download
                  >
                    JSON Report
                  </a>
                  <a
                    href={buildEvaluationReportUrl(detail.id, "csv")}
                    className="btn btn-secondary btn-sm"
                    download
                  >
                    CSV Summary
                  </a>
                  <a
                    href={buildEvaluationReportUrl(detail.id, "html")}
                    className="btn btn-secondary btn-sm"
                    download
                  >
                    Printable HTML
                  </a>
                  <a
                    href={buildEvaluationReportUrl(detail.id, "markdown")}
                    className="btn btn-secondary btn-sm"
                    download
                  >
                    Markdown
                  </a>
                </div>
              )}
            </div>

            {detail.test_reuse_summary?.warning && (
              <div className="eda-warning-box" role="alert">
                <strong>Held-Out Test Reuse Warning:</strong> {detail.test_reuse_summary.warning}
              </div>
            )}

            {detail.error_message && (
              <div className="alert-error" role="alert">
                {detail.error_message}
              </div>
            )}

            <div className="train-kpi-row">
              <div className="train-kpi-card">
                <span className="train-kpi-label">Primary Metric ({detail.primary_metric})</span>
                <span className="train-kpi-value">{fmtNum(detail.primary_metric_value)}</span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">Evaluated Observations</span>
                <span className="train-kpi-value">{detail.n_observations}</span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">Algorithm</span>
                <span className="train-kpi-value">{detail.display_name}</span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">Duration</span>
                <span className="train-kpi-value">
                  {detail.duration_seconds != null ? `${fmtNum(detail.duration_seconds, 2)}s` : "—"}
                </span>
              </div>
            </div>

            {detail.status === "completed" && (
              <nav className="eval-tabs" aria-label="Evaluation sections">
                {[
                  ["overview", "Overview & Generalization"],
                  ["diagnostics", isRegression ? "Regression Diagnostics" : "Classification Diagnostics"],
                  ["baseline", "Baseline & Uncertainty"],
                  ["insights", `Insights (${(detail.insights || []).length})`],
                ].map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    className={activeTab === id ? "active" : ""}
                    onClick={() => setActiveTab(id)}
                  >
                    {label}
                  </button>
                ))}
              </nav>
            )}
          </section>

          {detail.status === "completed" && activeTab === "overview" && (
            <section className="card stack">
              <h2>Evaluation Overview &amp; Generalization</h2>
              <div className="eda-note-box">
                <strong>Dataset:</strong> {detail.dataset_name || detail.dataset_id} ·{" "}
                <strong>Experiment:</strong> {detail.experiment_name || detail.experiment_id} ·{" "}
                <strong>Split ID:</strong> <code>{detail.split_id}</code> ·{" "}
                <strong>Artifact ID:</strong> <code>{detail.artifact_id}</code>
              </div>

              {generalization && (
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Source</th>
                        <th>{generalization.primary_metric} ({generalization.direction})</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(generalization.scores_by_source || {}).map(([src, val]) => (
                        <tr key={src}>
                          <td>{src.replaceAll("_", " ")}</td>
                          <td>
                            <strong>{fmtNum(val)}</strong>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {generalization?.caveat && <p className="muted">{generalization.caveat}</p>}
            </section>
          )}

          {detail.status === "completed" && activeTab === "diagnostics" && (
            <div className="stack">
              {!isRegression ? (
                renderClassificationDashboard ? (
                  renderClassificationDashboard({ detail, metricsData, diagnosticsData })
                ) : (
                  <ClassificationEvaluationDashboard
                    metricsData={metricsData}
                    diagnosticsData={diagnosticsData}
                  />
                )
              ) : renderRegressionDashboard ? (
                renderRegressionDashboard({ detail, metricsData, diagnosticsData })
              ) : (
                <RegressionEvaluationDashboard
                  metricsData={metricsData}
                  diagnosticsData={diagnosticsData}
                />
              )}
            </div>
          )}

          {detail.status === "completed" && activeTab === "baseline" && (
            <section className="card stack">
              <h2>Baseline Comparison &amp; Uncertainty</h2>
              {baselineComp ? (
                <div className="stack">
                  <div className="eda-note-box">
                    <strong>{baselineComp.baseline_name}:</strong> Candidate{" "}
                    <code>{baselineComp.primary_metric}</code> ={" "}
                    <strong>{fmtNum(baselineComp.primary_comparison?.candidate_value)}</strong> vs.
                    Baseline{" "}
                    <strong>{fmtNum(baselineComp.primary_comparison?.baseline_value)}</strong>{" "}
                    (delta: {fmtNum(baselineComp.primary_comparison?.absolute_improvement)})
                  </div>
                  <p className="muted">{baselineComp.deployment_caveat}</p>
                </div>
              ) : (
                <p className="muted">No compatible baseline comparison recorded for this run.</p>
              )}

              {uncertainty?.bootstrap_ci && (
                <div className="eda-note-box">
                  <strong>Independent Bootstrap CI:</strong>{" "}
                  {uncertainty.bootstrap_ci.available
                    ? `${fmtNum(uncertainty.bootstrap_ci.point_estimate)} (95% CI: [${fmtNum(
                        uncertainty.bootstrap_ci.ci_lower
                      )}, ${fmtNum(uncertainty.bootstrap_ci.ci_upper)}], SE=${fmtNum(
                        uncertainty.bootstrap_ci.bootstrap_standard_error
                      )})`
                    : uncertainty.bootstrap_ci.reason}
                </div>
              )}

              {uncertainty?.cv_fold_dispersion?.available && (
                <div className="eda-note-box">
                  <strong>CV Fold Dispersion ({uncertainty.cv_fold_dispersion.fold_count} folds):</strong>{" "}
                  Mean {fmtNum(uncertainty.cv_fold_dispersion.mean)} · SD{" "}
                  {fmtNum(uncertainty.cv_fold_dispersion.standard_deviation)} · Range [
                  {fmtNum(uncertainty.cv_fold_dispersion.min)},{" "}
                  {fmtNum(uncertainty.cv_fold_dispersion.max)}].{" "}
                  <em>{uncertainty.cv_fold_dispersion.naive_ci_omitted_reason}</em>
                </div>
              )}
            </section>
          )}

          {detail.status === "completed" && activeTab === "insights" && (
            <section className="card stack">
              <h2>Evidence-Based Evaluation Insights</h2>
              {(detail.insights || []).map((ins) => (
                <div
                  key={ins.id}
                  className={`eval-insight-card severity-${ins.severity || "info"}`}
                >
                  <strong>{ins.title}</strong>
                  <p style={{ margin: 0 }}>{ins.explanation}</p>
                  <p className="muted" style={{ margin: 0, fontSize: "0.84rem" }}>
                    <strong>Source:</strong> {ins.evaluation_source} · <strong>Metric:</strong>{" "}
                    <code>{ins.supporting_metric}</code> · <strong>Next step:</strong>{" "}
                    {ins.suggested_investigation}
                  </p>
                  <p className="muted" style={{ margin: 0, fontSize: "0.8rem" }}>
                    <strong>Limitations:</strong> {ins.limitations}
                  </p>
                </div>
              ))}
            </section>
          )}
        </div>
      ) : null}
    </main>
  );
}

export default EvaluationWorkspacePage;
