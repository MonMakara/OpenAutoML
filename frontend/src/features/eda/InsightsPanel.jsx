import { useCallback, useEffect, useState } from "react";

import { fetchEdaInsights } from "../../services/edaApi.js";
import GlossaryTip from "./GlossaryTip.jsx";

const DEFAULT_API = { fetchEdaInsights };

const CATEGORY_META = {
  factual_observation: { label: "Factual Observation", className: "eda-badge-factual" },
  heuristic_warning: { label: "Heuristic Warning", className: "eda-badge-warning" },
  suggested_investigation: { label: "Suggested Investigation", className: "eda-badge-investigation" },
};

function InsightsPanel({ datasetId, columns, api = DEFAULT_API }) {
  const [targetColumn, setTargetColumn] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadInsights = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const payload = targetColumn ? { target_column: targetColumn } : {};
        const data = await api.fetchEdaInsights(datasetId, payload, { signal });
        setResult(data.result);
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to generate statistical insights.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, datasetId, targetColumn]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadInsights(controller.signal);
    return () => controller.abort();
  }, [loadInsights]);

  const allInsights = result?.insights || [];
  const filteredInsights =
    categoryFilter === "all"
      ? allInsights
      : allInsights.filter((item) => item.category === categoryFilter);

  return (
    <div className="stack">
      <div className="eda-controls" aria-label="Insights controls">
        <div className="eda-control-group">
          <label htmlFor="eda-ins-target">Optional Target Context</label>
          <select
            id="eda-ins-target"
            value={targetColumn}
            onChange={(e) => setTargetColumn(e.target.value)}
          >
            <option value="">None (dataset-wide insights only)</option>
            {columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.detected_type})
              </option>
            ))}
          </select>
        </div>

        <div className="eda-control-group">
          <label htmlFor="eda-ins-cat">Filter by Category</label>
          <select
            id="eda-ins-cat"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
          >
            <option value="all">All ({allInsights.length})</option>
            <option value="factual_observation">
              Factual Observations ({result?.counts_by_category?.factual_observation ?? 0})
            </option>
            <option value="heuristic_warning">
              Heuristic Warnings ({result?.counts_by_category?.heuristic_warning ?? 0})
            </option>
            <option value="suggested_investigation">
              Suggested Investigations ({result?.counts_by_category?.suggested_investigation ?? 0})
            </option>
          </select>
        </div>
      </div>

      {loading && (
        <section className="card" role="status">
          <p className="muted">Evaluating deterministic statistical insight rules...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadInsights()}>
            Retry
          </button>
        </div>
      )}

      {!loading && !error && result && (
        <>
          <div className="eda-note-box" role="note">
            {result.disclaimer}
          </div>

          {filteredInsights.length === 0 ? (
            <section className="card">
              <p className="muted">
                No statistical insights matched the current filter. That means no heuristic flags
                were triggered for this view.
              </p>
            </section>
          ) : (
            <div>
              {filteredInsights.map((item) => {
                const badge = CATEGORY_META[item.category] || {
                  label: item.category,
                  className: "eda-badge-factual",
                };
                return (
                  <article key={item.id} className="eda-insight-card">
                    <div className="eda-insight-header">
                      <strong>{item.title}</strong>
                      <span className={`eda-badge ${badge.className}`}>{badge.label}</span>
                    </div>
                    <p>{item.observation}</p>
                    <p className="muted">
                      <strong>Note:</strong> {item.limitation}
                    </p>
                    <details className="eda-glossary-details">
                      <summary>Supporting measurements &amp; threshold</summary>
                      <p>
                        <strong>Measurements:</strong> {JSON.stringify(item.measurements)}
                      </p>
                      {item.threshold && (
                        <p>
                          <strong>Heuristic threshold:</strong> {JSON.stringify(item.threshold)}
                        </p>
                      )}
                    </details>
                  </article>
                );
              })}
            </div>
          )}

          <GlossaryTip
            terms={[
              "correlation",
              "skewness",
              "standard_deviation",
              "cardinality",
              "outliers",
              "class_imbalance",
            ]}
          />
        </>
      )}
    </div>
  );
}

export default InsightsPanel;
