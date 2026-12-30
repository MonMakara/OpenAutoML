import { useCallback, useEffect, useRef, useState } from "react";

import {
  cancelOptimizationRun,
  fetchOptimizationResults,
  fetchOptimizationRun,
  fetchOptimizationStatus,
  refitOptimizationTrial,
  resumeOptimizationRun,
} from "../../services/optimizationApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../training/training.css";
import "./optimization.css";

const TERMINAL_STATUSES = new Set([
  "completed",
  "partially_completed",
  "failed",
  "cancelled",
  "interrupted",
]);

const DEFAULT_API = {
  fetchOptimizationRun,
  fetchOptimizationStatus,
  fetchOptimizationResults,
  cancelOptimizationRun,
  resumeOptimizationRun,
  refitOptimizationTrial,
};

function formatSeconds(sec) {
  if (sec === null || sec === undefined) return "—";
  return `${Number(sec).toFixed(2)}s`;
}

function formatScore(val) {
  if (val === null || val === undefined) return "—";
  return Number(val).toFixed(4);
}

function OptimizationMonitorPage({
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
  const [actionBusy, setActionBusy] = useState(false);

  const pollTimerRef = useRef(null);

  const loadFullResults = useCallback(
    async (signal) => {
      try {
        const res = await api.fetchOptimizationResults(runId, { signal });
        if (!signal?.aborted) setResultsData(res);
      } catch (err) {
        if (err.name !== "AbortError") {
          setPollWarning(err.message || "Unable to load optimization results.");
        }
      }
    },
    [api, runId]
  );

  const refreshRunDetail = useCallback(
    async (signal) => {
      const detail = await api.fetchOptimizationRun(runId, { signal });
      if (signal?.aborted) return null;
      setRunDetail(detail);
      return detail;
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
        const detail = await api.fetchOptimizationRun(runId, { signal: controller.signal });
        if (cancelledEffect) return;
        setRunDetail(detail);
        const used =
          (detail.completed_trials || 0) +
          (detail.failed_trials || 0) +
          (detail.pruned_trials || 0);
        setLiveStatus({
          status: detail.status,
          current_stage: detail.current_stage,
          current_model_id: detail.current_model_id,
          current_trial_number: detail.current_trial_number || 0,
          current_fold: detail.current_fold || 0,
          total_folds: detail.total_folds || 0,
          max_trials: detail.max_trials || 0,
          completed_trials: detail.completed_trials || 0,
          failed_trials: detail.failed_trials || 0,
          pruned_trials: detail.pruned_trials || 0,
          remaining_trial_budget: Math.max((detail.max_trials || 0) - used, 0),
          best_trial_id: detail.best_trial_id,
          best_score: detail.best_score,
          resumed_count: detail.resumed_count || 0,
          resume_note: detail.resume_note,
          cancel_requested: Boolean(detail.cancel_requested),
          elapsed_seconds: detail.duration_seconds,
          duration_seconds: detail.duration_seconds,
          warnings: detail.warnings || [],
          error_message: detail.error_message,
        });

        if (TERMINAL_STATUSES.has(detail.status)) {
          await loadFullResults(controller.signal);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load optimization run.");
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
    let inFlight = false;

    const pollOnce = async () => {
      if (inFlight || controller.signal.aborted) return;
      inFlight = true;
      try {
        const statusData = await api.fetchOptimizationStatus(runId, {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setPollWarning("");
        setLiveStatus(statusData);

        if (TERMINAL_STATUSES.has(statusData.status)) {
          if (pollTimerRef.current) clearInterval(pollTimerRef.current);
          await refreshRunDetail(controller.signal);
          await loadFullResults(controller.signal);
        }
      } catch (err) {
        if (err.name !== "AbortError") {
          setPollWarning(
            `Temporary polling issue (${err.message || "connection error"}). Retrying…`
          );
        }
      } finally {
        inFlight = false;
      }
    };

    pollTimerRef.current = setInterval(pollOnce, pollIntervalMs);
    return () => {
      controller.abort();
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    };
  }, [api, isTerminal, loadFullResults, loading, pollIntervalMs, refreshRunDetail, runDetail, runId]);

  const handleCancel = async () => {
    setActionBusy(true);
    setError("");
    try {
      const resp = await api.cancelOptimizationRun(runId);
      setLiveStatus((prev) =>
        prev
          ? {
              ...prev,
              status: resp.status,
              cancel_requested: resp.cancel_requested,
            }
          : prev
      );
    } catch (err) {
      setError(err.message || "Failed to request cancellation.");
    } finally {
      setActionBusy(false);
    }
  };

  const handleResume = async () => {
    setActionBusy(true);
    setError("");
    try {
      const resp = await api.resumeOptimizationRun(runId);
      setResultsData(null);
      setLiveStatus((prev) =>
        prev
          ? {
              ...prev,
              status: resp.status,
              resumed_count: resp.resumed_count,
              resume_note: resp.resume_note,
              cancel_requested: false,
            }
          : prev
      );
    } catch (err) {
      setError(err.message || "Failed to resume optimization run.");
    } finally {
      setActionBusy(false);
    }
  };

  const handleResultsRefresh = async () => {
    await refreshRunDetail();
    await loadFullResults();
  };

  const canResume =
    (currentStatus === "interrupted" || currentStatus === "cancelled") &&
    (liveStatus?.remaining_trial_budget ?? 0) > 0;

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">
            {runDetail ? runDetail.name : "Hyperparameter Optimization Monitor"}
          </h1>
          <p className="app-subtitle">
            {runDetail
              ? `${runDetail.method.replaceAll("_", " ")} · ${runDetail.problem_type.replaceAll(
                  "_",
                  " "
                )} · Primary metric: ${runDetail.primary_metric} (${runDetail.direction})`
              : `Run ID: ${runId}`}
          </p>
        </div>
        <div className="eda-header-actions">
          {!isTerminal && (
            <button
              type="button"
              className="btn btn-danger btn-sm"
              disabled={actionBusy || Boolean(liveStatus?.cancel_requested)}
              onClick={handleCancel}
            >
              {liveStatus?.cancel_requested ? "Cancelling…" : "Cancel Optimization"}
            </button>
          )}
          {canResume && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={actionBusy}
              onClick={handleResume}
            >
              {actionBusy ? "Resuming…" : "Resume Remaining Trials"}
            </button>
          )}
          <a href="#/optimization/new" className="btn btn-secondary btn-sm">
            New Optimization
          </a>
          <a href="#/optimization" className="btn btn-secondary btn-sm">
            Optimization History
          </a>
        </div>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}
      {pollWarning && (
        <div className="eda-warning-box" role="status" style={{ marginBottom: "0.75rem" }}>
          {pollWarning}
        </div>
      )}

      {loading ? (
        <section className="card">
          <p className="muted">Loading optimization run status…</p>
        </section>
      ) : runDetail && liveStatus ? (
        <div className="stack">
          <section className="card stack">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "0.5rem",
              }}
            >
              <h2 style={{ margin: 0 }}>Live Execution Progress</h2>
              <span className={`format-pill train-status-${currentStatus}`}>
                {currentStatus.replaceAll("_", " ")}
              </span>
            </div>

            <div className="train-kpi-row">
              <div className="train-kpi-card">
                <span className="train-kpi-label">Search Method</span>
                <span className="train-kpi-value">{runDetail.method.replaceAll("_", " ")}</span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">Completed Trials</span>
                <span className="train-kpi-value">
                  {liveStatus.completed_trials} / {liveStatus.max_trials}
                </span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">Failed / Pruned</span>
                <span className="train-kpi-value">
                  {liveStatus.failed_trials} failed · {liveStatus.pruned_trials} pruned
                </span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">Remaining Trial Budget</span>
                <span className="train-kpi-value">{liveStatus.remaining_trial_budget}</span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">
                  Best Observed ({runDetail.primary_metric})
                </span>
                <span className="train-kpi-value">{formatScore(liveStatus.best_score)}</span>
              </div>
              <div className="train-kpi-card">
                <span className="train-kpi-label">Elapsed Time</span>
                <span className="train-kpi-value">
                  {formatSeconds(liveStatus.elapsed_seconds ?? liveStatus.duration_seconds)}
                </span>
              </div>
            </div>

            <div className="eda-note-box">
              <strong>Current Stage:</strong> {liveStatus.current_stage} ·{" "}
              <strong>Current Model:</strong> {liveStatus.current_model_id || "—"} ·{" "}
              <strong>Current Trial:</strong> #{liveStatus.current_trial_number || 0} ·{" "}
              <strong>Fold:</strong>{" "}
              {liveStatus.total_folds > 0
                ? `${liveStatus.current_fold} / ${liveStatus.total_folds}`
                : "—"}
            </div>

            {liveStatus.resume_note && (
              <div className="eda-warning-box">
                <strong>Continuation Notice (Resumed {liveStatus.resumed_count}x):</strong>{" "}
                {liveStatus.resume_note}
              </div>
            )}

            {liveStatus.error_message && (
              <div className="alert-error" role="alert">
                {liveStatus.error_message}
              </div>
            )}

            {(liveStatus.warnings || []).length > 0 && (
              <div className="eda-warning-box">
                <strong>Warnings:</strong>
                <ul style={{ margin: "0.35rem 0 0", paddingLeft: "1.2rem" }}>
                  {liveStatus.warnings.map((w, idx) => (
                    <li key={`${idx}-${w}`}>{w}</li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          {isTerminal && resultsData && renderResultsSection && (
            renderResultsSection({
              runDetail,
              resultsData,
              api,
              onRefresh: handleResultsRefresh,
            })
          )}

          {isTerminal && resultsData && !renderResultsSection && (
            <section className="card">
              <h2>Optimization Complete</h2>
              <p className="muted">
                Recorded {(resultsData.trials || []).length} trial(s). Best score:{" "}
                <strong>{formatScore(resultsData.best_score)}</strong>.
              </p>
            </section>
          )}
        </div>
      ) : null}
    </main>
  );
}

export default OptimizationMonitorPage;
