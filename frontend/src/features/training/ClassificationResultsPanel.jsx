import { useMemo, useState } from "react";

import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";

const DISPLAY_METRICS = [
  { id: "f1", label: "F1-Score" },
  { id: "accuracy", label: "Accuracy" },
  { id: "balanced_accuracy", label: "Balanced Accuracy" },
  { id: "precision", label: "Precision" },
  { id: "recall", label: "Recall" },
  { id: "roc_auc", label: "ROC-AUC" },
  { id: "pr_auc", label: "PR-AUC" },
  { id: "log_loss", label: "Log Loss (lower is better)" },
  { id: "matthews_corrcoef", label: "MCC" },
  { id: "cohen_kappa", label: "Cohen's Kappa" },
];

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

function ClassificationResultsPanel({
  resultsData,
  api,
  onRefreshResults = null,
}) {
  const [selectedMetric, setSelectedMetric] = useState(
    resultsData.primary_metric || "f1"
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
  const evalLabel =
    resultsData.evaluation_source === "cross_validation"
      ? "Cross-Validation Score (Training Partition Only)"
      : "Validation Partition Score (Held-Out Test Reserved)";

  const sortedCandidates = useMemo(() => {
    const copy = [...candidates];
    const isLowerBetter = selectedMetric === "log_loss";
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
  }, [candidates, selectedMetric, sortBy]);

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
      .map((fr) => ({
        label: `Fold ${fr.fold_index + 1}`,
        value: Number((fr.metrics?.values?.[selectedMetric] ?? 0).toFixed(4)),
        detail: `${fr.val_rows} val rows`,
      }));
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
      setRefitError(err.message || "Failed to refit selected candidate.");
    } finally {
      setRefittingId("");
    }
  };

  return (
    <div className="stack">
      <section className="card stack">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
          <div>
            <h2>Classification Validation Comparison</h2>
            <p className="muted" style={{ margin: 0 }}>
              Evaluation Source: <strong>{evalLabel}</strong> · Primary Metric:{" "}
              <strong>{resultsData.primary_metric}</strong>
            </p>
          </div>
          <div className="eda-controls">
            <div className="eda-control-group">
              <label htmlFor="res-metric-select">Chart / Sort Metric</label>
              <select
                id="res-metric-select"
                value={selectedMetric}
                onChange={(e) => setSelectedMetric(e.target.value)}
              >
                {DISPLAY_METRICS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="eda-control-group">
              <label htmlFor="res-sort-select">Sort Table By</label>
              <select
                id="res-sort-select"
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
          {comparison?.top_eligible_label && (
            <p style={{ marginTop: "0.35rem", marginBottom: 0 }}>
              <strong>Top-Ranked Eligible Candidate:</strong> {comparison.top_eligible_label}
              {comparison.top_model_beats_baseline === true && " (outperformed baseline)"}
              {comparison.top_model_beats_baseline === false &&
                " (did NOT outperform baseline — inspect features and class balance)"}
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
                <th scope="col">Model</th>
                <th scope="col">Status</th>
                <th scope="col">Primary ({resultsData.primary_metric})</th>
                <th scope="col">Accuracy</th>
                <th scope="col">Precision</th>
                <th scope="col">Recall</th>
                <th scope="col">F1</th>
                <th scope="col">Bal. Acc</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">Duration</th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {sortedCandidates.map((cand) => (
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
                  <td>{fmtNum(getMetricMean(cand, "accuracy"))}</td>
                  <td>{fmtNum(getMetricMean(cand, "precision"))}</td>
                  <td>{fmtNum(getMetricMean(cand, "recall"))}</td>
                  <td>{fmtNum(getMetricMean(cand, "f1"))}</td>
                  <td>{fmtNum(getMetricMean(cand, "balanced_accuracy"))}</td>
                  <td>{fmtNum(getMetricMean(cand, "roc_auc"))}</td>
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
              ))}
            </tbody>
          </table>
        </div>

        <label className="prep-col-chip">
          <input
            type="checkbox"
            checked={includeValRefit}
            onChange={(e) => setIncludeValRefit(e.target.checked)}
          />
          Include validation partition rows when refitting selected model (held-out test always
          stays excluded)
        </label>

        {barItems.length > 0 && (
          <BarHistogramChart
            title={`Model Comparison — ${selectedMetric} (${evalLabel})`}
            subtitle="Baseline classifier shown in slate; candidate models shown in blue."
            xLabel="Candidate Model"
            yLabel={selectedMetric}
            mode="bar"
            items={barItems}
          />
        )}
      </section>

      {inspected && (
        <section className="card stack">
          <h3>Candidate Details: {inspected.label}</h3>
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

          {inspected.validation_metrics?.per_class && (
            <div>
              <strong>Per-Class Validation Metrics (Single Validation Partition)</strong>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col">Precision</th>
                      <th scope="col">Recall</th>
                      <th scope="col">F1</th>
                      <th scope="col">Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(inspected.validation_metrics.per_class).map(([cls, vals]) => (
                      <tr key={cls}>
                        <td>{cls}</td>
                        <td>{fmtNum(vals.precision)}</td>
                        <td>{fmtNum(vals.recall)}</td>
                        <td>{fmtNum(vals.f1)}</td>
                        <td>{vals.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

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

export default ClassificationResultsPanel;
