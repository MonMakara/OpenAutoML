import { useMemo, useState } from "react";

import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";
import RegressionDiagnosticsCharts from "./RegressionDiagnosticsCharts.jsx";

const REGRESSION_METRICS = [
  { id: "rmse", label: "RMSE (lower is better)", direction: "minimize" },
  { id: "mae", label: "MAE (lower is better)", direction: "minimize" },
  { id: "mse", label: "MSE (lower is better)", direction: "minimize" },
  { id: "r2", label: "R² — Coefficient of Determination (higher is better)", direction: "maximize" },
  { id: "explained_variance", label: "Explained Variance (higher is better)", direction: "maximize" },
  { id: "median_ae", label: "Median AE (lower is better)", direction: "minimize" },
  { id: "mape", label: "MAPE (lower is better)", direction: "minimize" },
  { id: "smape", label: "SMAPE (lower is better)", direction: "minimize" },
  { id: "msle", label: "MSLE (lower is better)", direction: "minimize" },
  { id: "rmsle", label: "RMSLE (lower is better)", direction: "minimize" },
];

const METRIC_BY_ID = Object.fromEntries(REGRESSION_METRICS.map((m) => [m.id, m]));

function getMetricMean(cand, metricId) {
  const entry = cand.aggregated_metrics?.[metricId];
  if (entry && entry.mean !== null && entry.mean !== undefined) {
    return Number(entry.mean);
  }
  return null;
}

function fmtNum(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(4);
}

function RegressionResultsPanel({
  resultsData,
  api,
  onRefreshResults = null,
  renderDiagnostics = null,
}) {
  const [selectedMetric, setSelectedMetric] = useState(
    resultsData.primary_metric || "rmse"
  );
  const [sortBy, setSortBy] = useState("rank");
  const [inspectedCandidateId, setInspectedCandidateId] = useState(() => {
    const first = (resultsData.candidates || []).find(
      (c) => c.rank === 1 && !c.is_baseline
    );
    return first?.id || resultsData.candidates?.[0]?.id || null;
  });
  const [includeValRefit, setIncludeValRefit] = useState(false);
  const [refittingId, setRefittingId] = useState("");
  const [refitMessage, setRefitMessage] = useState("");
  const [refitError, setRefitError] = useState("");

  const candidates = useMemo(() => resultsData.candidates || [], [resultsData.candidates]);
  const comparison = resultsData.comparison || null;
  const primarySpec = METRIC_BY_ID[resultsData.primary_metric] || {
    id: resultsData.primary_metric,
    label: resultsData.primary_metric,
    direction: comparison?.direction || "minimize",
  };
  const selectedSpec = METRIC_BY_ID[selectedMetric] || {
    id: selectedMetric,
    label: selectedMetric,
    direction: "minimize",
  };

  const evalLabel =
    resultsData.evaluation_source === "cross_validation"
      ? "Cross-Validation Score (Training Partition Only)"
      : "Validation Partition Score (Held-Out Test Reserved)";

  const sortedCandidates = useMemo(() => {
    const copy = [...candidates];
    const isLowerBetter = selectedSpec.direction === "minimize";
    copy.sort((a, b) => {
      if (sortBy === "rank") {
        const ra = a.rank ?? 9999;
        const rb = b.rank ?? 9999;
        return ra - rb;
      }
      if (sortBy === "duration") {
        return (a.total_duration_seconds || 0) - (b.total_duration_seconds || 0);
      }
      const va = getMetricMean(a, selectedMetric);
      const vb = getMetricMean(b, selectedMetric);
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      return isLowerBetter ? va - vb : vb - va;
    });
    return copy;
  }, [candidates, selectedMetric, selectedSpec.direction, sortBy]);

  const barItems = useMemo(() => {
    return sortedCandidates
      .filter((c) => getMetricMean(c, selectedMetric) !== null)
      .map((c) => ({
        label: c.label,
        value: Number(getMetricMean(c, selectedMetric).toFixed(4)),
        detail: c.is_baseline ? "Baseline" : `Rank #${c.rank ?? "—"}`,
        color: c.is_baseline ? "#64748b" : "#2563eb",
      }));
  }, [sortedCandidates, selectedMetric]);

  const inspected = candidates.find((c) => c.id === inspectedCandidateId) || null;
  const foldBarItems = useMemo(() => {
    if (!inspected?.fold_results?.length) return [];
    return inspected.fold_results
      .filter((fr) => fr.status === "completed")
      .map((fr) => {
        const raw = fr.metrics?.values?.[selectedMetric];
        return {
          label: `Fold ${fr.fold_index + 1}`,
          value: raw !== null && raw !== undefined ? Number(Number(raw).toFixed(4)) : 0,
          detail: `${fr.val_rows} val rows`,
        };
      });
  }, [inspected, selectedMetric]);

  const handleRefit = async (cand) => {
    setRefittingId(cand.id);
    setRefitMessage("");
    setRefitError("");
    try {
      const art = await api.refitTrainingCandidate(resultsData.id, cand.id, includeValRefit);
      setRefitMessage(
        `Refitted '${cand.label}' on [${(art.refit_partitions_used || []).join(", ")}] ` +
          `(${art.refit_row_count} rows; ${art.held_out_test_row_count} held-out test rows untouched). ` +
          `Artifact ID: ${art.id}`
      );
      if (onRefreshResults) await onRefreshResults();
    } catch (err) {
      setRefitError(err.message || "Failed to refit selected regressor.");
    } finally {
      setRefittingId("");
    }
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
          <div>
            <h2>Regression Validation Comparison</h2>
            <p className="muted" style={{ margin: 0 }}>
              Evaluation Source: <strong>{evalLabel}</strong> · Primary Metric:{" "}
              <strong>{resultsData.primary_metric}</strong> (
              {primarySpec.direction === "minimize" ? "lower is better" : "higher is better"})
            </p>
          </div>
          <div className="eda-controls">
            <div className="eda-control-group">
              <label htmlFor="reg-metric-select">Chart / Sort Metric</label>
              <select
                id="reg-metric-select"
                value={selectedMetric}
                onChange={(e) => setSelectedMetric(e.target.value)}
              >
                {REGRESSION_METRICS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="eda-control-group">
              <label htmlFor="reg-sort-select">Sort Table By</label>
              <select
                id="reg-sort-select"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value)}
              >
                <option value="rank">Primary Metric Rank</option>
                <option value="metric">Selected Metric</option>
                <option value="duration">Fastest Duration</option>
              </select>
            </div>
          </div>
        </div>

        <div className="eda-note-box" role="note">
          {comparison?.governance_note ||
            "Candidate rankings reflect validation/cross-validation performance only. Held-out test data is never used for candidate ranking."}
          <p style={{ marginTop: "0.35rem", marginBottom: 0 }}>
            <strong>Metric note:</strong> All error metrics (RMSE, MAE, MSE, Median AE) are computed
            in original target units (lower is better). R² measures explained variance relative to a
            mean predictor and can be negative when a model performs worse than predicting the mean.
          </p>
          {comparison?.top_eligible_label && (
            <p style={{ marginTop: "0.35rem", marginBottom: 0 }}>
              <strong>Top-Ranked Eligible Candidate:</strong> {comparison.top_eligible_label}
              {comparison.top_model_beats_baseline === true && " (outperformed DummyRegressor baseline)"}
              {comparison.top_model_beats_baseline === false &&
                " (did NOT outperform DummyRegressor baseline — inspect features, outliers, or scaling)"}
            </p>
          )}
        </div>

        {refitMessage && (
          <div className="eda-note-box" role="status">
            {refitMessage}
          </div>
        )}
        {refitError && (
          <div className="alert-error" role="alert">
            {refitError}
          </div>
        )}

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Rank</th>
                <th scope="col">Regressor</th>
                <th scope="col">Status</th>
                <th scope="col">Primary ({resultsData.primary_metric})</th>
                <th scope="col">RMSE</th>
                <th scope="col">MAE</th>
                <th scope="col">MSE</th>
                <th scope="col">R²</th>
                <th scope="col">Median AE</th>
                <th scope="col">MAPE</th>
                <th scope="col">SMAPE</th>
                <th scope="col">Duration</th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {sortedCandidates.map((cand) => {
                const r2Val = getMetricMean(cand, "r2");
                return (
                  <tr key={cand.id}>
                    <td>{cand.rank ? `#${cand.rank}` : "—"}</td>
                    <td>
                      <strong>{cand.label}</strong>{" "}
                      {cand.is_baseline && <span className="format-pill">Baseline</span>}
                      {resultsData.selected_candidate_id === cand.id && (
                        <span className="status-pill train-status-completed">Refitted</span>
                      )}
                    </td>
                    <td>
                      <span className={`status-pill train-status-${cand.status}`}>
                        {cand.status}
                      </span>
                    </td>
                    <td>
                      {fmtNum(cand.primary_metric_value)}
                      {cand.primary_metric_std !== null && cand.primary_metric_std !== undefined
                        ? ` ± ${Number(cand.primary_metric_std).toFixed(4)}`
                        : ""}
                    </td>
                    <td>{fmtNum(getMetricMean(cand, "rmse"))}</td>
                    <td>{fmtNum(getMetricMean(cand, "mae"))}</td>
                    <td>{fmtNum(getMetricMean(cand, "mse"))}</td>
                    <td>
                      {fmtNum(r2Val)}
                      {r2Val !== null && r2Val < 0 && (
                        <span className="format-pill" title="Worse than mean baseline">
                          {" "}
                          &lt; 0
                        </span>
                      )}
                    </td>
                    <td>{fmtNum(getMetricMean(cand, "median_ae"))}</td>
                    <td>{fmtNum(getMetricMean(cand, "mape"))}</td>
                    <td>{fmtNum(getMetricMean(cand, "smape"))}</td>
                    <td>{Number(cand.total_duration_seconds || 0).toFixed(2)}s</td>
                    <td>
                      <div className="prep-step-actions">
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => setInspectedCandidateId(cand.id)}
                        >
                          Details
                        </button>
                        {cand.status === "completed" && !cand.is_baseline && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={refittingId === cand.id}
                            onClick={() => handleRefit(cand)}
                          >
                            {refittingId === cand.id ? "Refitting…" : "Refit & Save"}
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <label className="prep-col-chip">
          <input
            type="checkbox"
            checked={includeValRefit}
            onChange={(e) => setIncludeValRefit(e.target.checked)}
          />
          Include validation partition rows when refitting selected regressor (held-out test always
          stays excluded)
        </label>

        {barItems.length > 0 && (
          <BarHistogramChart
            title={`Regressor Comparison — ${selectedMetric} (${evalLabel})`}
            subtitle={`Direction: ${
              selectedSpec.direction === "minimize" ? "lower is better" : "higher is better"
            }. Baseline regressor shown in slate; candidates shown in blue.`}
            xLabel="Candidate Regressor"
            yLabel={selectedMetric}
            mode="bar"
            items={barItems}
          />
        )}
      </section>

      {inspected && (
        <section className="card stack">
          <h3>Regressor Details: {inspected.label}</h3>

          {inspected.target_transform_method && inspected.target_transform_method !== "none" && (
            <div className="eda-note-box">
              <strong>Target Transformation:</strong> <code>{inspected.target_transform_method}</code>{" "}
              (fitted on training data only; metrics and residuals reported in original target units)
            </div>
          )}

          {inspected.target_metadata && (
            <div className="eda-note-box">
              <strong>Training Target Summary ({inspected.target_metadata.target_column}):</strong>{" "}
              min {fmtNum(inspected.target_metadata.min)}, median{" "}
              {fmtNum(inspected.target_metadata.median)}, max{" "}
              {fmtNum(inspected.target_metadata.max)} (std {fmtNum(inspected.target_metadata.std)})
            </div>
          )}

          {inspected.error_message && (
            <div className="alert-error" role="alert">
              <strong>Failure ({inspected.error_code || "Error"}):</strong>{" "}
              {inspected.error_message}
            </div>
          )}
          {inspected.ineligibility_reason && !inspected.error_message && (
            <div className="eda-warning-box">{inspected.ineligibility_reason}</div>
          )}

          {foldBarItems.length > 0 && (
            <BarHistogramChart
              title={`Cross-Validation Fold Scores — ${inspected.label} (${selectedMetric})`}
              subtitle={`${inspected.successful_folds} of ${inspected.total_folds} folds completed`}
              xLabel="Fold"
              yLabel={selectedMetric}
              mode="bar"
              items={foldBarItems}
            />
          )}

          {inspected.diagnostics &&
            (renderDiagnostics ? (
              renderDiagnostics(inspected)
            ) : (
              <RegressionDiagnosticsCharts
                diagnostics={inspected.diagnostics}
                modelLabel={inspected.label}
              />
            ))}

          {(inspected.applied_adjustments || []).length > 0 && (
            <div className="eda-note-box">
              <strong>Recorded Pipeline Adjustments:</strong>
              <ul style={{ marginBottom: 0 }}>
                {inspected.applied_adjustments.map((adj, idx) => (
                  <li key={idx}>{adj}</li>
                ))}
              </ul>
            </div>
          )}

          {(inspected.warnings || []).length > 0 && (
            <div className="stack">
              {inspected.warnings.map((w, idx) => (
                <div key={idx} className="eda-warning-box">
                  {w}
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {(resultsData.artifacts || []).length > 0 && (
        <section className="card stack">
          <h3>Saved Internal Pipeline Artifacts ({resultsData.artifacts.length})</h3>
          <p className="muted">
            Trusted internal joblib bundles verified via SHA-256 inside managed model storage.
          </p>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Artifact ID</th>
                  <th scope="col">Model</th>
                  <th scope="col">Refit Partitions</th>
                  <th scope="col">Refit Rows / Reserved Test</th>
                  <th scope="col">SHA-256</th>
                  <th scope="col">Size</th>
                </tr>
              </thead>
              <tbody>
                {resultsData.artifacts.map((art) => (
                  <tr key={art.id}>
                    <td>
                      <code>{art.id}</code>
                    </td>
                    <td>{art.model_id}</td>
                    <td>{(art.refit_partitions_used || []).join(" + ")}</td>
                    <td>
                      {art.refit_row_count} / {art.held_out_test_row_count}
                    </td>
                    <td>
                      <code>{art.sha256_checksum.slice(0, 16)}…</code>
                    </td>
                    <td>{(art.size_bytes / 1024).toFixed(1)} KB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

export default RegressionResultsPanel;
