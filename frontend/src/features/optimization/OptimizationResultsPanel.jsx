import { useMemo, useState } from "react";

import { buildOptimizationExportUrl } from "../../services/optimizationApi.js";
import OptimizationChartsPanel from "./OptimizationChartsPanel.jsx";
import { REUSE_OPT_CONFIG_STORAGE_KEY } from "./optimizationUtils.js";

const PAGE_SIZE = 10;

function formatNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function summarizeHyperparams(hp) {
  if (!hp || typeof hp !== "object") return "—";
  const entries = Object.entries(hp);
  if (entries.length === 0) return "Defaults";
  return entries
    .slice(0, 4)
    .map(([k, v]) => `${k}=${v === null ? "None" : String(v)}`)
    .join(", ");
}

function getSecondaryMetricKeys(problemType, primaryMetric) {
  const pool =
    problemType === "regression"
      ? ["rmse", "mae", "r2", "medae"]
      : ["accuracy", "f1", "precision", "recall", "roc_auc"];
  return pool.filter((k) => k !== primaryMetric).slice(0, 3);
}

function OptimizationResultsPanel({
  runDetail,
  resultsData,
  api,
  onRefresh,
}) {
  const ranking = resultsData?.ranking || {};
  const trials = useMemo(() => resultsData?.trials || [], [resultsData]);
  const artifacts = resultsData?.artifacts || [];
  const primaryMetric = resultsData?.primary_metric || ranking.primary_metric || "score";
  const direction = resultsData?.direction || ranking.direction || "maximize";
  const problemType = resultsData?.problem_type || runDetail?.problem_type || "binary_classification";

  const [modelFilter, setModelFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const [sortBy, setSortBy] = useState("rank");
  const [page, setPage] = useState(1);
  const [inspectedTrialId, setInspectedTrialId] = useState(resultsData?.best_trial_id || "");
  const [includeValInRefit, setIncludeValInRefit] = useState(false);
  const [refittingTrialId, setRefittingTrialId] = useState("");
  const [refitError, setRefitError] = useState("");
  const [refitSuccess, setRefitSuccess] = useState("");

  const modelOptions = useMemo(() => {
    const map = new Map();
    trials.forEach((t) => {
      if (t.model_id && !map.has(t.model_id)) {
        map.set(t.model_id, t.display_name || t.model_id);
      }
    });
    return Array.from(map.entries());
  }, [trials]);

  const filteredSortedTrials = useMemo(() => {
    let list = trials.filter((t) => {
      if (modelFilter !== "all" && t.model_id !== modelFilter) return false;
      if (statusFilter !== "all" && t.status !== statusFilter) return false;
      return true;
    });

    list = [...list].sort((a, b) => {
      if (sortBy === "trial_number") {
        return (a.trial_number || 0) - (b.trial_number || 0);
      }
      if (sortBy === "duration") {
        return (a.total_duration_seconds || 0) - (b.total_duration_seconds || 0);
      }
      if (sortBy === "score") {
        const av = a.primary_metric_value;
        const bv = b.primary_metric_value;
        if (av == null && bv == null) return 0;
        if (av == null) return 1;
        if (bv == null) return -1;
        return direction === "minimize" ? av - bv : bv - av;
      }
      // Default: rank (eligible ranked first, then unranked by trial_number)
      if (a.rank != null && b.rank != null) return a.rank - b.rank;
      if (a.rank != null) return -1;
      if (b.rank != null) return 1;
      return (a.trial_number || 0) - (b.trial_number || 0);
    });
    return list;
  }, [direction, modelFilter, sortBy, statusFilter, trials]);

  const totalPages = Math.max(1, Math.ceil(filteredSortedTrials.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageTrials = filteredSortedTrials.slice(
    (safePage - 1) * PAGE_SIZE,
    safePage * PAGE_SIZE
  );

  const inspectedTrial =
    trials.find((t) => t.id === inspectedTrialId) ||
    trials.find((t) => t.id === resultsData?.best_trial_id) ||
    trials[0] ||
    null;

  const bestTrial = trials.find((t) => t.id === resultsData?.best_trial_id) || null;
  const secondaryKeys = getSecondaryMetricKeys(problemType, primaryMetric);

  const handleRefit = async (trialId) => {
    if (!api?.refitOptimizationTrial || !trialId) return;
    setRefittingTrialId(trialId);
    setRefitError("");
    setRefitSuccess("");
    try {
      const artifact = await api.refitOptimizationTrial(
        resultsData.id,
        trialId,
        includeValInRefit
      );
      setRefitSuccess(
        `Refit completed safely on ${artifact.refit_row_count} development rows (held-out test untouched: ${artifact.held_out_test_row_count} rows).`
      );
      if (onRefresh) await onRefresh();
    } catch (err) {
      setRefitError(err.message || "Failed to refit selected trial.");
    } finally {
      setRefittingTrialId("");
    }
  };

  const handleReuseConfig = () => {
    try {
      window.sessionStorage?.setItem(
        REUSE_OPT_CONFIG_STORAGE_KEY,
        JSON.stringify({
          experiment_id: resultsData.experiment_id,
          config: runDetail?.run_config || {},
        })
      );
    } catch {
      // Ignore storage errors in restricted environments.
    }
    window.location.hash = `#/optimization/new?experimentId=${encodeURIComponent(
      resultsData.experiment_id
    )}`;
  };

  return (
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
          <h2 style={{ margin: 0 }}>Optimization Results &amp; Governance</h2>
          <div className="train-tag-row">
            <a
              href={buildOptimizationExportUrl(resultsData.id, "json")}
              className="btn btn-secondary btn-sm"
              download
            >
              Export JSON
            </a>
            <a
              href={buildOptimizationExportUrl(resultsData.id, "csv")}
              className="btn btn-secondary btn-sm"
              download
            >
              Export CSV
            </a>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleReuseConfig}
            >
              Reuse Configuration
            </button>
          </div>
        </div>

        {ranking.selection_bias_note && (
          <div className="eda-note-box">
            <strong>Validation Boundary &amp; Selection Bias:</strong>{" "}
            {ranking.selection_bias_note}
          </div>
        )}
        {ranking.significance_note && (
          <p className="muted" style={{ margin: 0, fontSize: "0.84rem" }}>
            {ranking.significance_note}
          </p>
        )}

        {bestTrial ? (
          <div className="opt-space-panel">
            <div className="opt-param-header">
              <div>
                <strong>
                  Best Eligible Configuration: {bestTrial.display_name} (Trial #
                  {bestTrial.trial_number})
                </strong>
                <div className="muted" style={{ fontSize: "0.85rem" }}>
                  {primaryMetric} ({direction}):{" "}
                  <strong>{formatNum(bestTrial.primary_metric_value)}</strong>
                  {bestTrial.primary_metric_std != null &&
                    ` ± ${formatNum(bestTrial.primary_metric_std)}`}
                  {ranking.baseline_score != null && (
                    <>
                      {" "}
                      · Baseline: {formatNum(ranking.baseline_score)}{" "}
                      {ranking.best_beats_baseline === true
                        ? "(beats baseline)"
                        : ranking.best_beats_baseline === false
                          ? "(does not beat baseline)"
                          : ""}
                    </>
                  )}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={Boolean(refittingTrialId)}
                onClick={() => handleRefit(bestTrial.id)}
              >
                {refittingTrialId === bestTrial.id
                  ? "Refitting Pipeline…"
                  : "Refit & Save Best Pipeline"}
              </button>
            </div>
            <pre className="opt-code-block">
              {JSON.stringify(bestTrial.hyperparameters || {}, null, 2)}
            </pre>
            <label className="prep-col-chip">
              <input
                type="checkbox"
                checked={includeValInRefit}
                onChange={(e) => setIncludeValInRefit(e.target.checked)}
              />
              Include validation partition during refit (held-out test remains strictly excluded)
            </label>
          </div>
        ) : (
          <div className="eda-warning-box">
            No eligible completed non-baseline trial is available to select or refit.
          </div>
        )}

        {refitError && (
          <div className="alert-error" role="alert">
            {refitError}
          </div>
        )}
        {refitSuccess && (
          <div className="eda-note-box" role="status">
            {refitSuccess}
          </div>
        )}
      </section>

      {(ranking.model_comparison || []).length > 0 && (
        <section className="card stack">
          <h2>Default vs. Optimized vs. Baseline Comparison</h2>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Algorithm</th>
                  <th>Default ({primaryMetric})</th>
                  <th>Optimized ({primaryMetric})</th>
                  <th>Improvement Over Default</th>
                  <th>Baseline ({primaryMetric})</th>
                  <th>Best Trial</th>
                </tr>
              </thead>
              <tbody>
                {ranking.model_comparison.map((row) => (
                  <tr key={row.model_id}>
                    <td>
                      <strong>{row.display_name}</strong>
                    </td>
                    <td>{formatNum(row.default_score)}</td>
                    <td>
                      <strong>{formatNum(row.optimized_score)}</strong>
                    </td>
                    <td>
                      {row.improvement_over_default == null
                        ? "—"
                        : `${row.improvement_over_default >= 0 ? "+" : ""}${formatNum(
                            row.improvement_over_default
                          )}`}
                    </td>
                    <td>{formatNum(row.baseline_score)}</td>
                    <td>{row.best_trial_number != null ? `#${row.best_trial_number}` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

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
          <h2 style={{ margin: 0 }}>Trial Leaderboard ({filteredSortedTrials.length} trials)</h2>
          <div className="train-tag-row">
            <select
              aria-label="Filter trials by algorithm"
              value={modelFilter}
              onChange={(e) => {
                setModelFilter(e.target.value);
                setPage(1);
              }}
            >
              <option value="all">All Algorithms</option>
              {modelOptions.map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
            </select>
            <select
              aria-label="Filter trials by status"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value);
                setPage(1);
              }}
            >
              <option value="all">All Statuses</option>
              <option value="completed">Completed</option>
              <option value="pruned">Pruned</option>
              <option value="failed">Failed</option>
            </select>
            <select
              aria-label="Sort trials"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value)}
            >
              <option value="rank">Sort: Rank</option>
              <option value="score">Sort: Primary Metric</option>
              <option value="trial_number">Sort: Trial Number</option>
              <option value="duration">Sort: Duration</option>
            </select>
          </div>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Trial</th>
                <th>Algorithm</th>
                <th>Hyperparameters</th>
                <th>{primaryMetric} (mean ± std)</th>
                {secondaryKeys.map((k) => (
                  <th key={k}>{k}</th>
                ))}
                <th>Duration</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {pageTrials.map((tr) => (
                <tr key={tr.id}>
                  <td>{tr.rank != null ? `#${tr.rank}` : "—"}</td>
                  <td>#{tr.trial_number}</td>
                  <td>
                    <strong>{tr.display_name}</strong>
                    {tr.is_baseline && (
                      <span className="format-pill" style={{ marginLeft: "0.35rem" }}>
                        Baseline
                      </span>
                    )}
                    {tr.is_default_reference && (
                      <span className="format-pill" style={{ marginLeft: "0.35rem" }}>
                        Default
                      </span>
                    )}
                  </td>
                  <td style={{ fontSize: "0.8rem" }}>
                    <code>{summarizeHyperparams(tr.hyperparameters)}</code>
                  </td>
                  <td>
                    <strong>{formatNum(tr.primary_metric_value)}</strong>
                    {tr.primary_metric_std != null && (
                      <span className="muted"> ± {formatNum(tr.primary_metric_std)}</span>
                    )}
                  </td>
                  {secondaryKeys.map((k) => (
                    <td key={k}>{formatNum(tr.aggregated_metrics?.[k]?.mean)}</td>
                  ))}
                  <td>{formatNum(tr.total_duration_seconds, 2)}s</td>
                  <td>
                    <span
                      className={`format-pill ${
                        tr.status === "pruned"
                          ? "opt-status-pruned"
                          : `train-status-${tr.status}`
                      }`}
                    >
                      {tr.status}
                    </span>
                  </td>
                  <td>
                    <div className="train-tag-row">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => setInspectedTrialId(tr.id)}
                      >
                        Details
                      </button>
                      {tr.eligible_for_ranking && !tr.is_baseline && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={Boolean(refittingTrialId)}
                          onClick={() => handleRefit(tr.id)}
                        >
                          Refit
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {totalPages > 1 && (
          <div className="pagination-controls">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              Previous
            </button>
            <span className="muted">
              Page {safePage} of {totalPages}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            >
              Next
            </button>
          </div>
        )}
      </section>

      {inspectedTrial && (
        <section className="card stack">
          <h2>
            Trial #{inspectedTrial.trial_number} Inspector — {inspectedTrial.display_name}
          </h2>
          <div className="eda-note-box">
            <strong>Status:</strong> {inspectedTrial.status} · <strong>Folds:</strong>{" "}
            {inspectedTrial.successful_folds}/{inspectedTrial.total_folds} succeeded ·{" "}
            <strong>Eligible for Ranking:</strong>{" "}
            {inspectedTrial.eligible_for_ranking ? "Yes" : "No"}
            {inspectedTrial.ineligibility_reason && ` (${inspectedTrial.ineligibility_reason})`}
            {inspectedTrial.pruning_reason && ` · Pruned: ${inspectedTrial.pruning_reason}`}
          </div>
          {inspectedTrial.error_message && (
            <div className="alert-error">{inspectedTrial.error_message}</div>
          )}
          <div className="opt-chart-grid">
            <div>
              <h3 style={{ marginTop: 0 }}>Requested Hyperparameters</h3>
              <pre className="opt-code-block">
                {JSON.stringify(inspectedTrial.hyperparameters || {}, null, 2)}
              </pre>
            </div>
            <div>
              <h3 style={{ marginTop: 0 }}>Effective Hyperparameters</h3>
              <pre className="opt-code-block">
                {JSON.stringify(inspectedTrial.effective_hyperparameters || {}, null, 2)}
              </pre>
            </div>
          </div>

          {inspectedTrial.early_stopping_info && (
            <div className="eda-note-box">
              <strong>Early Stopping:</strong>{" "}
              {inspectedTrial.early_stopping_info.enabled
                ? `Enabled (inner validation fraction ${inspectedTrial.early_stopping_info.validation_fraction})`
                : `Not active (${inspectedTrial.early_stopping_info.reason || "disabled"})`}
            </div>
          )}

          {(inspectedTrial.fold_results || []).length > 0 && (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Fold</th>
                    <th>Status</th>
                    <th>Train Rows</th>
                    <th>Val Rows</th>
                    <th>{primaryMetric}</th>
                    <th>Fit (s)</th>
                  </tr>
                </thead>
                <tbody>
                  {inspectedTrial.fold_results.map((f) => (
                    <tr key={f.fold_index}>
                      <td>Fold {f.fold_index + 1}</td>
                      <td>{f.status}</td>
                      <td>{f.train_rows ?? "—"}</td>
                      <td>{f.val_rows ?? "—"}</td>
                      <td>{formatNum(f.metrics?.[primaryMetric])}</td>
                      <td>{formatNum(f.fit_duration_seconds, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      <OptimizationChartsPanel resultsData={resultsData} selectedTrial={inspectedTrial} />

      <section className="card stack">
        <h2>Saved Internal Refit Artifacts ({artifacts.length})</h2>
        {artifacts.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            No refitted pipeline artifacts saved yet. Use &ldquo;Refit &amp; Save Best
            Pipeline&rdquo; above to fit the winning configuration on development data and verify
            its SHA-256 integrity checksum.
          </p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Algorithm</th>
                  <th>Partitions Used</th>
                  <th>Dev Rows</th>
                  <th>Held-Out Test Rows</th>
                  <th>SHA-256</th>
                  <th>Size</th>
                </tr>
              </thead>
              <tbody>
                {artifacts.map((art) => (
                  <tr key={art.id}>
                    <td>
                      <strong>{art.model_id}</strong>
                    </td>
                    <td>{(art.refit_partitions_used || []).join(" + ")}</td>
                    <td>{art.refit_row_count}</td>
                    <td>{art.held_out_test_row_count}</td>
                    <td>
                      <code>{String(art.sha256_checksum || "").slice(0, 12)}…</code>
                    </td>
                    <td>{(Number(art.size_bytes || 0) / 1024).toFixed(1)} KB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export default OptimizationResultsPanel;
