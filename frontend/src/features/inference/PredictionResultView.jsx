import "./inference.css";

function ProbabilityBarChart({ probabilities }) {
  const entries = Object.entries(probabilities || {});
  if (entries.length === 0) return null;
  const rowH = 30;
  const height = entries.length * rowH + 20;
  const width = 520;
  const labelW = 140;
  const barMaxW = 300;

  return (
    <svg
      className="inference-prob-svg"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Predicted class probability distribution"
    >
      <title>Predicted Class Probabilities</title>
      {entries.map(([cls, prob], idx) => {
        const y = 10 + idx * rowH;
        const pct = Math.max(0, Math.min(1, Number(prob) || 0));
        return (
          <g key={cls} transform={`translate(0, ${y})`}>
            <text x="4" y="17" fontSize="12" fill="#0f172a">
              {cls.length > 18 ? `${cls.slice(0, 17)}…` : cls}
            </text>
            <rect x={labelW} y="4" width={barMaxW} height="18" rx="4" fill="#e2e8f0" />
            <rect
              x={labelW}
              y="4"
              width={Math.max(2, pct * barMaxW)}
              height="18"
              rx="4"
              fill="#2563eb"
            />
            <text x={labelW + barMaxW + 8} y="17" fontSize="12" fontWeight="600" fill="#0f172a">
              {(pct * 100).toFixed(2)}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function PredictionResultView({
  result,
  explanation,
  explaining,
  onExplain,
}) {
  if (!result) return null;

  const isRegression = result.problem_type === "regression";

  return (
    <section className="card" style={{ marginTop: "1rem" }}>
      <div className="lifecycle-form-row">
        <h2 style={{ margin: 0, flex: 1 }}>
          {isRegression ? "Regression Prediction Result" : "Classification Prediction Result"}
        </h2>
        {onExplain && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={explaining}
            onClick={onExplain}
          >
            {explaining ? "Explaining..." : "Explain Prediction"}
          </button>
        )}
      </div>

      <div className="inference-result-hero">
        <div className="lifecycle-kpi-label">
          {isRegression
            ? `Predicted ${result.target_column}${result.target_units ? ` (${result.target_units})` : ""}`
            : `Predicted Class (${result.target_column})`}
        </div>
        <div className="inference-result-value">
          {isRegression ? Number(result.prediction).toFixed(4) : String(result.prediction)}
        </div>
        <div className="muted" style={{ fontSize: "0.84rem" }}>
          Model Version: <code>{result.model_version_id || result.artifact_id}</code> · Timestamp:{" "}
          {result.timestamp ? new Date(result.timestamp).toLocaleString() : "—"} · Latency:{" "}
          {result.duration_ms ?? "—"} ms
        </div>
        {isRegression && (
          <div className="muted" style={{ fontSize: "0.84rem", marginTop: "0.25rem" }}>
            Point prediction (target transform:{" "}
            <code>{result.target_transform_method || "none"}</code>; no unverified prediction
            interval claimed).
          </div>
        )}
        {!isRegression && result.decision_threshold_applied !== null && result.decision_threshold_applied !== undefined && (
          <div className="muted" style={{ fontSize: "0.84rem", marginTop: "0.25rem" }}>
            Applied decision threshold: <strong>{result.decision_threshold_applied}</strong>{" "}
            (positive class: <code>{result.positive_class}</code>)
          </div>
        )}
      </div>

      {!isRegression && result.probabilities && (
        <div>
          <h3>
            Class Probabilities{" "}
            <span className="format-pill">{result.probability_source}</span>
          </h3>
          <ProbabilityBarChart probabilities={result.probabilities} />
          {result.probability_note && (
            <p className="muted" style={{ fontSize: "0.84rem" }}>
              {result.probability_note}
            </p>
          )}
        </div>
      )}

      {!isRegression && !result.probabilities && result.decision_score !== null && result.decision_score !== undefined && (
        <div className="lifecycle-notice">
          <strong>Decision Function Score (not a probability):</strong>{" "}
          <code>{JSON.stringify(result.decision_score)}</code>
        </div>
      )}

      {(result.warnings || []).length > 0 && (
        <div className="lifecycle-notice" role="status">
          <strong>Input & Scope Warnings (Advisory Only)</strong>
          <ul>
            {result.warnings.map((w, idx) => (
              <li key={`${w.code}-${idx}`}>
                <code>{w.code}</code>: {w.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      {result.reliability_note && (
        <p className="muted" style={{ fontSize: "0.82rem", marginTop: "0.5rem" }}>
          {result.reliability_note}
        </p>
      )}

      {explanation && (
        <div style={{ marginTop: "1rem" }}>
          <h3>Local Prediction Explanation</h3>
          {(explanation.output_space_disclosures || []).map((note, idx) => (
            <div key={idx} className="lifecycle-notice">
              {note}
            </div>
          ))}
          <pre className="lifecycle-pre">
            {JSON.stringify(
              {
                method: explanation.explanation?.method,
                output_space: explanation.explanation?.output_space,
                background_source: explanation.background_source,
                top_contributions:
                  explanation.explanation?.contributions?.slice(0, 10) ||
                  explanation.explanation?.waterfall?.slice(0, 10) ||
                  [],
              },
              null,
              2
            )}
          </pre>
        </div>
      )}
    </section>
  );
}

export default PredictionResultView;
