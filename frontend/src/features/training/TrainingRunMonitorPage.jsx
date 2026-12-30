import { useCallback, useEffect, useRef, useState } from "react";

import {
  cancelTrainingRun,
  fetchTrainingRun,
  fetchTrainingRunResults,
  fetchTrainingRunStatus,
  refitTrainingCandidate,
} from "../../services/trainingApi.js";
import ClassificationResultsPanel from "./ClassificationResultsPanel.jsx";
import RegressionResultsPanel from "./RegressionResultsPanel.jsx";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "./training.css";

const TERMINAL_STATUSES = new Set([
  "completed",
  "partially_completed",
  "failed",
  "cancelled",
  "interrupted",
]);

const DEFAULT_API = {
  fetchTrainingRun,
  fetchTrainingRunStatus,
  fetchTrainingRunResults,
  cancelTrainingRun,
  refitTrainingCandidate,
};

function formatDuration(sec) {
  if (sec === null || sec === undefined) return "—";
  return `${Number(sec).toFixed(2)}s`;
}

function TrainingRunMonitorPage({
  runId,
  api = DEFAULT_API,
  pollIntervalMs = 1500,
  renderResultsSection = null,
}) {
  const [runDetail, setRunDetail] = useState(null);
  const [liveStatus, setLiveStatus] = useState(null);
  const [resultsData, setResultsData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [pollWarning, setPollWarning] = useState("");
  const [cancelling, setCancelling] = useState(false);

  const pollTimerRef = useRef(null);

  const loadFullResults = useCallback(
    async (signal) => {
      try {
        const res = await api.fetchTrainingRunResults(runId, { signal });
        if (!signal?.aborted) setResultsData(res);
      } catch (err) {
        if (err.name !== "AbortError") {
          setPollWarning(err.message || "Unable to load detailed results.");
        }
      }
    },
    [api, runId]
  );

  useEffect(() => {
    const controller = new AbortController();
    let cancelledEffect = false;

    async function loadInitial() {
      setLoading(true);
      setError("");
      try {
        const detail = await api.fetchTrainingRun(runId, { signal: controller.signal });
        if (cancelledEffect) return;
        setRunDetail(detail);
        setLiveStatus({
          status: detail.status,
          current_stage: detail.current_stage,
          current_model_id: detail.current_model_id,
          current_model_label: detail.current_model_label,
          current_fold: detail.current_fold,
          total_folds: detail.total_folds,
          total_candidates: detail.total_candidates,
          completed_candidates: detail.completed_candidates,
          failed_candidates: detail.failed_candidates,
          cancel_requested: detail.cancel_requested,
          elapsed_seconds: detail.duration_seconds,
          warnings: detail.warnings || [],
          error_message: detail.error_message,
          candidates: detail.candidates || [],
        });

        if (TERMINAL_STATUSES.has(detail.status)) {
          await loadFullResults(controller.signal);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load training run.");
      } finally {
        if (!cancelledEffect) setLoading(false);
      }
    }

    loadInitial();
    return () => {
      cancelledEffect = true;
      controller.abort();
    };
  }, [api, loadFullResults, runId]);

  const currentStatus = liveStatus?.status || runDetail?.status || "pending";
  const isTerminal = TERMINAL_STATUSES.has(currentStatus);

  useEffect(() => {
    if (loading || !runDetail || isTerminal) {
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
      return undefined;
    }

    const controller = new AbortController();
    async function pollOnce() {
      try {
        const st = await api.fetchTrainingRunStatus(runId, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setPollWarning("");
        setLiveStatus(st);
        if (TERMINAL_STATUSES.has(st.status)) {
          if (pollTimerRef.current) clearInterval(pollTimerRef.current);
          const refreshed = await api.fetchTrainingRun(runId, { signal: controller.signal });
          if (!controller.signal.aborted) setRunDetail(refreshed);
          await loadFullResults(controller.signal);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setPollWarning(
          "Temporary connection issue while polling training status. Retrying automatically…"
        );
      }
    }

    pollTimerRef.current = setInterval(pollOnce, pollIntervalMs);
    return () => {
      controller.abort();
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    };
  }, [api, isTerminal, loadFullResults, loading, pollIntervalMs, runDetail, runId]);

  const handleCancel = async () => {
    setCancelling(true);
    setPollWarning("");
    try {
      const resp = await api.cancelTrainingRun(runId);
      setLiveStatus((prev) =>
        prev ? { ...prev, status: resp.status, cancel_requested: resp.cancel_requested } : prev
      );
    } catch (err) {
      setPollWarning(err.message || "Failed to request cancellation.");
    } finally {
      setCancelling(false);
    }
  };

  const candidates = liveStatus?.candidates || runDetail?.candidates || [];
  const warnings = liveStatus?.warnings || runDetail?.warnings || [];

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">{runDetail?.name || "Training Run Monitor"}</h1>
          <p className="app-subtitle">
            {runDetail
              ? `Experiment: ${runDetail.experiment_name || runDetail.experiment_id} · Dataset: ${
                  runDetail.dataset_display_name || runDetail.dataset_id
                } · ${runDetail.problem_type.replaceAll("_", " ")}`
              : "Monitoring local supervised training run"}
          </p>
        </div>
        <div className="eda-header-actions">
          {!isTerminal && runDetail && (
            <button
              type="button"
              className="btn btn-danger btn-sm"
              disabled={cancelling || currentStatus === "cancelling"}
              onClick={handleCancel}
            >
              {currentStatus === "cancelling" ? "Cancelling…" : "Cancel Training"}
            </button>
          )}
          {runDetail && (
            <a
              href={`#/experiments/${encodeURIComponent(runDetail.experiment_id)}`}
              className="btn btn-secondary btn-sm"
            >
              Return to Experiment
            </a>
          )}
          <a href="#/training" className="btn btn-secondary btn-sm">
            Training History
          </a>
        </div>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}

      {pollWarning && (
        <div className="eda-warning-box" role="status">
          {pollWarning}
        </div>
      )}

      {loading ? (
        <section className="card">
          <p className="muted">Loading training run status…</p>
        </section>
      ) : (
        runDetail && (
          <div className="stack">
            <section className="card stack">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <h2>Execution Status</h2>
                <span className={`status-pill train-status-${currentStatus}`}>
                  {currentStatus.replaceAll("_", " ")}
                </span>
              </div>

              <div className="train-kpi-row">
                <div className="train-kpi-card">
                  <span className="train-kpi-label">Current Stage</span>
                  <span className="train-kpi-value">
                    {(liveStatus?.current_stage || "queued").replaceAll("_", " ")}
                  </span>
                </div>
                <div className="train-kpi-card">
                  <span className="train-kpi-label">Active Model</span>
                  <span className="train-kpi-value">
                    {isTerminal ? "—" : liveStatus?.current_model_label || "Waiting…"}
                  </span>
                </div>
                <div className="train-kpi-card">
                  <span className="train-kpi-label">Completed Candidates</span>
                  <span className="train-kpi-value">
                    {liveStatus?.completed_candidates ?? 0} / {liveStatus?.total_candidates ?? 0}
                  </span>
                </div>
                <div className="train-kpi-card">
                  <span className="train-kpi-label">Current Fold</span>
                  <span className="train-kpi-value">
                    {liveStatus?.total_folds > 0
                      ? `${liveStatus.current_fold} / ${liveStatus.total_folds}`
                      : "Holdout split"}
                  </span>
                </div>
                <div className="train-kpi-card">
                  <span className="train-kpi-label">Elapsed Time</span>
                  <span className="train-kpi-value">
                    {formatDuration(liveStatus?.elapsed_seconds)}
                  </span>
                </div>
              </div>

              {(liveStatus?.error_message || runDetail.error_message) && (
                <div className="alert-error" role="alert">
                  {liveStatus?.error_message || runDetail.error_message}
                </div>
              )}

              {warnings.map((w, idx) => (
                <div key={idx} className="eda-warning-box">
                  {w}
                </div>
              ))}

              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Candidate</th>
                      <th scope="col">Status</th>
                      <th scope="col">Folds</th>
                      <th scope="col">Primary ({runDetail.primary_metric})</th>
                      <th scope="col">Duration</th>
                      <th scope="col">Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {candidates.map((cand) => (
                      <tr key={cand.id}>
                        <td>
                          <strong>{cand.label}</strong>{" "}
                          {cand.is_baseline && <span className="format-pill">Baseline</span>}
                        </td>
                        <td>
                          <span className={`status-pill train-status-${cand.status}`}>
                            {cand.status}
                          </span>
                        </td>
                        <td>
                          {cand.total_folds > 0
                            ? `${cand.successful_folds}/${cand.total_folds}`
                            : "—"}
                        </td>
                        <td>
                          {cand.primary_metric_value !== null &&
                          cand.primary_metric_value !== undefined
                            ? cand.primary_metric_value.toFixed(4)
                            : "—"}
                        </td>
                        <td>{formatDuration(cand.total_duration_seconds)}</td>
                        <td className="muted">{cand.error_message || cand.ineligibility_reason || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {isTerminal &&
              resultsData &&
              (renderResultsSection ? (
                renderResultsSection({
                  runDetail,
                  resultsData,
                  api,
                  onRefreshResults: () => loadFullResults(),
                })
              ) : resultsData.problem_type === "regression" ? (
                <RegressionResultsPanel
                  resultsData={resultsData}
                  api={api}
                  onRefreshResults={() => loadFullResults()}
                />
              ) : (
                <ClassificationResultsPanel
                  resultsData={resultsData}
                  api={api}
                  onRefreshResults={() => loadFullResults()}
                />
              ))}
          </div>
        )
      )}
    </main>
  );
}

export default TrainingRunMonitorPage;
