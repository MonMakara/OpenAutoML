import { useCallback, useEffect, useState } from "react";

import { fetchEdaTarget } from "../../services/edaApi.js";
import BarHistogramChart from "./charts/BarHistogramChart.jsx";
import BoxPlotChart from "./charts/BoxPlotChart.jsx";
import GlossaryTip from "./GlossaryTip.jsx";

const DEFAULT_API = { fetchEdaTarget };

function TargetExplorationPanel({ datasetId, columns, api = DEFAULT_API }) {
  const defaultTarget = columns.length ? columns[columns.length - 1].name : "";
  const [targetColumn, setTargetColumn] = useState(defaultTarget);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadTarget = useCallback(
    async (signal) => {
      if (!targetColumn) return;
      setLoading(true);
      setError("");
      try {
        const data = await api.fetchEdaTarget(
          datasetId,
          { target_column: targetColumn },
          { signal }
        );
        setResult(data.result);
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load target exploration.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, datasetId, targetColumn]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadTarget(controller.signal);
    return () => controller.abort();
  }, [loadTarget]);

  if (!columns.length) {
    return (
      <section className="card">
        <p className="muted">No columns available to explore as a potential target.</p>
      </section>
    );
  }

  return (
    <div className="stack">
      <div className="eda-controls" aria-label="Target exploration controls">
        <div className="eda-control-group">
          <label htmlFor="eda-target-col">Candidate Target Column (Temporary Preview)</label>
          <select
            id="eda-target-col"
            value={targetColumn}
            onChange={(e) => setTargetColumn(e.target.value)}
          >
            {columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.detected_type})
              </option>
            ))}
          </select>
        </div>
      </div>

      {loading && (
        <section className="card" role="status">
          <p className="muted">Exploring candidate target column...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadTarget()}>
            Retry
          </button>
        </div>
      )}

      {!loading && !error && result && (
        <>
          <section className="card">
            <h3>Exploratory Task Suggestion</h3>
            <div className="eda-stats-grid">
              <div className="eda-stat-tile">
                <div className="eda-stat-label">Candidate Target</div>
                <div className="eda-stat-value">{result.target_column}</div>
              </div>
              <div className="eda-stat-tile">
                <div className="eda-stat-label">Suggested Task (Not Final)</div>
                <div className="eda-stat-value">
                  {result.suggested_task_type?.replaceAll("_", " ")}
                </div>
              </div>
              <div className="eda-stat-tile">
                <div className="eda-stat-label">Unique Values</div>
                <div className="eda-stat-value">{result.unique_count?.toLocaleString()}</div>
              </div>
              <div className="eda-stat-tile">
                <div className="eda-stat-label">Missing Target Values</div>
                <div className="eda-stat-value">
                  {result.missing_count?.toLocaleString()} ({result.missing_percentage}%)
                </div>
              </div>
            </div>
            <p>{result.suggestion_rationale}</p>
            <div className="eda-note-box">{result.suggestion_disclaimer}</div>
          </section>

          {(result.warnings || []).length > 0 && (
            <section className="card" aria-label="Target warnings">
              <h3>Target Warnings</h3>
              {result.warnings.map((w, idx) => (
                <div
                  key={`${w.code}-${idx}`}
                  className={`eda-warning-box${w.severity === "high" ? " high" : ""}`}
                  role="note"
                >
                  <strong>{w.code.replaceAll("_", " ")}:</strong> {w.message}
                </div>
              ))}
            </section>
          )}

          {result.classification && (
            <>
              <section className="card">
                <h3>Potential Classification Target Summary</h3>
                <div className="eda-stats-grid">
                  <div className="eda-stat-tile">
                    <div className="eda-stat-label">Classes</div>
                    <div className="eda-stat-value">{result.classification.num_classes}</div>
                  </div>
                  <div className="eda-stat-tile">
                    <div className="eda-stat-label">Majority Class</div>
                    <div className="eda-stat-value">
                      {result.classification.majority_class
                        ? `${result.classification.majority_class.label} (${result.classification.majority_class.percentage}%)`
                        : "—"}
                    </div>
                  </div>
                  <div className="eda-stat-tile">
                    <div className="eda-stat-label">Minority Class</div>
                    <div className="eda-stat-value">
                      {result.classification.minority_class
                        ? `${result.classification.minority_class.label} (${result.classification.minority_class.percentage}%)`
                        : "—"}
                    </div>
                  </div>
                  <div className="eda-stat-tile">
                    <div className="eda-stat-label">Imbalance Ratio</div>
                    <div className="eda-stat-value">
                      {result.classification.imbalance_ratio !== null
                        ? `${result.classification.imbalance_ratio}:1 (${result.classification.imbalance_level})`
                        : "N/A"}
                    </div>
                  </div>
                </div>
              </section>

              <BarHistogramChart
                title={`Class Distribution — ${result.target_column}`}
                subtitle="Valid non-null class counts (no resampling applied)."
                xLabel={result.target_column}
                yLabel="Count"
                mode="bar"
                items={(result.classification.class_distribution || []).map((c) => ({
                  label: c.label,
                  value: c.count,
                  percentage: c.percentage,
                }))}
              />
            </>
          )}

          {result.regression && (
            <>
              <BarHistogramChart
                title={`Target Distribution Histogram — ${result.target_column}`}
                subtitle={`Skewness: ${result.regression.skewness ?? "N/A"} · Missing: ${result.regression.missing_count}`}
                xLabel={result.target_column}
                yLabel="Frequency"
                mode="histogram"
                items={(result.regression.histogram?.bins || []).map((b) => ({
                  label: b.label,
                  value: b.count,
                  percentage: b.percentage,
                }))}
              />

              {result.regression.box_plot && (
                <BoxPlotChart
                  title={`Target Box Plot — ${result.target_column}`}
                  valueLabel={result.target_column}
                  boxes={[
                    {
                      label: result.target_column,
                      min: result.regression.box_plot.min,
                      whisker_low: result.regression.box_plot.lower_whisker,
                      q1: result.regression.box_plot.q1,
                      median: result.regression.box_plot.median,
                      q3: result.regression.box_plot.q3,
                      whisker_high: result.regression.box_plot.upper_whisker,
                      max: result.regression.box_plot.max,
                      outliers: result.regression.box_plot.outlier_sample || [],
                    },
                  ]}
                />
              )}

              {(result.regression.feature_relationships || []).length > 0 && (
                <section className="card">
                  <h3>Top Numerical Feature Correlations with {result.target_column}</h3>
                  <p className="muted">
                    Exploratory associations only; strong correlation does not imply causation or
                    guarantee predictive usefulness.
                  </p>
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th scope="col">Feature</th>
                          <th scope="col">Pearson r</th>
                          <th scope="col">Spearman ρ</th>
                          <th scope="col">Valid Pairs</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.regression.feature_relationships.map((rel) => (
                          <tr key={rel.feature}>
                            <td>{rel.feature}</td>
                            <td>{rel.pearson ?? "N/A"}</td>
                            <td>{rel.spearman ?? "N/A"}</td>
                            <td>{rel.valid_pair_count?.toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </>
          )}

          <GlossaryTip terms={["class_imbalance", "skewness", "correlation", "cardinality"]} />
        </>
      )}
    </div>
  );
}

export default TargetExplorationPanel;
