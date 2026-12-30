import { useMemo, useState } from "react";

import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";

function formatVal(v) {
  if (v === null || v === undefined) return "None";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(4);
  return String(v);
}

function OptimizationHistorySvg({ history = [], primaryMetric = "score", direction = "maximize" }) {
  const [hoverInfo, setHoverInfo] = useState("");
  const validPoints = history.filter(
    (h) => !h.is_baseline && typeof h.score === "number" && Number.isFinite(h.score)
  );

  if (validPoints.length === 0) {
    return (
      <div className="opt-chart-card">
        <h3 style={{ margin: 0 }}>Optimization History</h3>
        <p className="muted">No completed non-baseline trials available yet.</p>
      </div>
    );
  }

  const width = 620;
  const height = 240;
  const pad = { top: 20, right: 20, bottom: 38, left: 58 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xVals = validPoints.map((p) => Number(p.trial_number));
  const yVals = [
    ...validPoints.map((p) => Number(p.score)),
    ...validPoints
      .map((p) => p.best_so_far)
      .filter((v) => typeof v === "number" && Number.isFinite(v)),
  ];
  const minX = Math.min(...xVals);
  const maxX = Math.max(...xVals, minX + 1);
  const rawMinY = Math.min(...yVals);
  const rawMaxY = Math.max(...yVals);
  const spanY = rawMaxY - rawMinY || 1;
  const minY = rawMinY - spanY * 0.08;
  const maxY = rawMaxY + spanY * 0.08;

  const xScale = (x) => pad.left + ((x - minX) / (maxX - minX || 1)) * plotW;
  const yScale = (y) => pad.top + plotH - ((y - minY) / (maxY - minY || 1)) * plotH;

  const bestPath = validPoints
    .filter((p) => typeof p.best_so_far === "number" && Number.isFinite(p.best_so_far))
    .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xScale(p.trial_number).toFixed(1)} ${yScale(p.best_so_far).toFixed(1)}`)
    .join(" ");

  return (
    <div className="opt-chart-card">
      <div>
        <h3 style={{ margin: 0 }}>Optimization History ({primaryMetric})</h3>
        <p className="muted" style={{ margin: "0.2rem 0 0", fontSize: "0.82rem" }}>
          Validation score per trial (dots) and running best-so-far curve ({direction}).
        </p>
      </div>
      <svg
        className="opt-svg-chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Optimization history chart for ${primaryMetric}`}
      >
        <line
          x1={pad.left}
          y1={pad.top}
          x2={pad.left}
          y2={pad.top + plotH}
          stroke="#cbd5e1"
        />
        <line
          x1={pad.left}
          y1={pad.top + plotH}
          x2={pad.left + plotW}
          y2={pad.top + plotH}
          stroke="#cbd5e1"
        />
        {[0, 0.5, 1].map((frac) => {
          const v = minY + frac * (maxY - minY);
          const y = yScale(v);
          return (
            <g key={frac}>
              <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#f1f5f9" />
              <text x={pad.left - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">
                {v.toFixed(3)}
              </text>
            </g>
          );
        })}
        {bestPath && (
          <path d={bestPath} fill="none" stroke="#2563eb" strokeWidth="2.2" />
        )}
        {validPoints.map((p) => {
          const cx = xScale(p.trial_number);
          const cy = yScale(p.score);
          const label = `Trial #${p.trial_number} (${p.display_name}): ${p.score.toFixed(4)} | Best so far: ${
            p.best_so_far != null ? p.best_so_far.toFixed(4) : "—"
          }`;
          return (
            <circle
              key={p.trial_number}
              cx={cx}
              cy={cy}
              r={p.is_default_reference ? 5 : 4}
              fill={p.is_default_reference ? "#d97706" : "#059669"}
              stroke="#ffffff"
              strokeWidth="1.2"
              onMouseEnter={() => setHoverInfo(label)}
              onMouseLeave={() => setHoverInfo("")}
            >
              <title>{label}</title>
            </circle>
          );
        })}
        <text
          x={pad.left + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          fontSize="11"
          fill="#475569"
        >
          Trial Number
        </text>
      </svg>
      {hoverInfo && (
        <p className="muted" style={{ margin: 0, fontSize: "0.8rem" }}>
          {hoverInfo}
        </p>
      )}
    </div>
  );
}

function ParamEffectSvg({ trials = [], paramName, primaryMetric = "score" }) {
  const points = trials
    .filter(
      (t) =>
        t.status === "completed" &&
        typeof t.primary_metric_value === "number" &&
        Number.isFinite(t.primary_metric_value) &&
        t.hyperparameters &&
        Object.prototype.hasOwnProperty.call(t.hyperparameters, paramName)
    )
    .map((t) => ({
      trialNumber: t.trial_number,
      rawVal: t.hyperparameters[paramName],
      score: t.primary_metric_value,
    }));

  if (!paramName || points.length === 0) {
    return <p className="muted">No completed trials contain parameter &ldquo;{paramName}&rdquo;.</p>;
  }

  const allNumeric = points.every(
    (p) => typeof p.rawVal === "number" && Number.isFinite(p.rawVal)
  );

  if (!allNumeric) {
    const grouped = new Map();
    points.forEach((p) => {
      const k = formatVal(p.rawVal);
      if (!grouped.has(k)) grouped.set(k, []);
      grouped.get(k).push(p.score);
    });
    const items = Array.from(grouped.entries()).map(([k, vals]) => {
      const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
      return {
        label: k,
        value: Number(avg.toFixed(4)),
        detail: `${vals.length} trial(s), mean ${primaryMetric} = ${avg.toFixed(4)}`,
      };
    });
    return (
      <BarHistogramChart
        title={`Parameter Effect: ${paramName}`}
        subtitle={`Mean ${primaryMetric} grouped by categorical value (associative view)`}
        xLabel={paramName}
        yLabel={primaryMetric}
        items={items}
      />
    );
  }

  const width = 580;
  const height = 220;
  const pad = { top: 18, right: 20, bottom: 36, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xs = points.map((p) => p.rawVal);
  const ys = points.map((p) => p.score);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const xSpan = maxX - minX || 1;
  const ySpan = maxY - minY || 1;

  const xScale = (x) => pad.left + ((x - minX) / xSpan) * plotW;
  const yScale = (y) => pad.top + plotH - ((y - minY) / ySpan) * plotH;

  return (
    <svg
      className="opt-svg-chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`Hyperparameter effect scatter chart for ${paramName}`}
    >
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + plotH} stroke="#cbd5e1" />
      <line
        x1={pad.left}
        y1={pad.top + plotH}
        x2={pad.left + plotW}
        y2={pad.top + plotH}
        stroke="#cbd5e1"
      />
      {points.map((p) => (
        <circle
          key={p.trialNumber}
          cx={xScale(p.rawVal)}
          cy={yScale(p.score)}
          r={4.5}
          fill="#7c3aed"
          opacity={0.85}
        >
          <title>
            Trial #{p.trialNumber}: {paramName}={formatVal(p.rawVal)}, {primaryMetric}=
            {p.score.toFixed(4)}
          </title>
        </circle>
      ))}
      <text
        x={pad.left + plotW / 2}
        y={height - 6}
        textAnchor="middle"
        fontSize="11"
        fill="#475569"
      >
        {paramName} ({minX.toPrecision(3)} → {maxX.toPrecision(3)})
      </text>
    </svg>
  );
}

function OptimizationChartsPanel({ resultsData, selectedTrial = null }) {
  const ranking = resultsData?.ranking || {};
  const trials = useMemo(() => resultsData?.trials || [], [resultsData]);
  const primaryMetric = resultsData?.primary_metric || ranking.primary_metric || "score";
  const direction = resultsData?.direction || ranking.direction || "maximize";

  const modelIds = useMemo(() => {
    const ids = new Set();
    trials.forEach((t) => {
      if (!t.is_baseline && t.model_id) ids.add(t.model_id);
    });
    return Array.from(ids);
  }, [trials]);

  const [selectedModelId, setSelectedModelId] = useState(() => modelIds[0] || "");
  const effectiveModelId = modelIds.includes(selectedModelId)
    ? selectedModelId
    : modelIds[0] || "";

  const modelTrials = useMemo(
    () => trials.filter((t) => t.model_id === effectiveModelId && !t.is_baseline),
    [effectiveModelId, trials]
  );

  const paramNames = useMemo(() => {
    const names = new Set();
    modelTrials.forEach((t) => {
      Object.keys(t.hyperparameters || {}).forEach((k) => names.add(k));
    });
    return Array.from(names);
  }, [modelTrials]);

  const [selectedParam, setSelectedParam] = useState("");
  const effectiveParam = paramNames.includes(selectedParam) ? selectedParam : paramNames[0] || "";

  const importanceInfo = ranking.parameter_importance?.[effectiveModelId] || null;
  const durationItems = (ranking.duration_by_model || []).map((d) => ({
    label: d.display_name || d.model_id,
    value: Number(d.mean_duration_seconds || 0),
    detail: `${d.trial_count} trial(s), total ${Number(d.total_duration_seconds || 0).toFixed(2)}s`,
  }));

  const comparison = ranking.model_comparison || [];
  const hasNegativeComparison = comparison.some(
    (c) =>
      (c.default_score !== null && c.default_score < 0) ||
      (c.optimized_score !== null && c.optimized_score < 0) ||
      (c.baseline_score !== null && c.baseline_score < 0)
  );

  const focusTrial =
    selectedTrial ||
    trials.find((t) => t.id === resultsData?.best_trial_id) ||
    trials.find((t) => t.status === "completed" && !t.is_baseline) ||
    null;

  const foldItems = (focusTrial?.fold_results || [])
    .filter((f) => f.status === "completed" && f.metrics?.[primaryMetric] !== undefined)
    .map((f) => ({
      label: `Fold ${f.fold_index + 1}`,
      value: Number(f.metrics[primaryMetric]),
      detail: `${primaryMetric} = ${Number(f.metrics[primaryMetric]).toFixed(4)}`,
    }));

  return (
    <section className="stack">
      <div className="opt-chart-grid">
        <OptimizationHistorySvg
          history={ranking.history || []}
          primaryMetric={primaryMetric}
          direction={direction}
        />

        <div className="opt-chart-card">
          <div className="opt-param-header">
            <h3 style={{ margin: 0 }}>Hyperparameter Effect</h3>
            <div className="train-tag-row">
              {modelIds.length > 0 && (
                <select
                  aria-label="Select model for hyperparameter effect"
                  value={effectiveModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                >
                  {modelIds.map((mid) => (
                    <option key={mid} value={mid}>
                      {mid}
                    </option>
                  ))}
                </select>
              )}
              {paramNames.length > 0 && (
                <select
                  aria-label="Select hyperparameter"
                  value={effectiveParam}
                  onChange={(e) => setSelectedParam(e.target.value)}
                >
                  {paramNames.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>
          <ParamEffectSvg
            trials={modelTrials}
            paramName={effectiveParam}
            primaryMetric={primaryMetric}
          />
        </div>
      </div>

      <div className="opt-chart-grid">
        <div className="opt-chart-card">
          <h3 style={{ margin: 0 }}>Parameter Importance ({effectiveModelId || "—"})</h3>
          {importanceInfo?.available ? (
            <>
              <BarHistogramChart
                title={`Associative Importance (${importanceInfo.completed_trials} completed trials)`}
                subtitle={importanceInfo.disclaimer}
                xLabel="Hyperparameter"
                yLabel="Normalized Importance"
                items={(importanceInfo.parameters || []).map((p) => ({
                  label: p.parameter,
                  value: Number(p.importance_score || 0),
                  detail: `${p.method} (n=${p.observed_trials})`,
                }))}
              />
            </>
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              {importanceInfo?.reason ||
                "Parameter importance requires at least 6 completed trials for the selected model."}
            </p>
          )}
        </div>

        <BarHistogramChart
          title="Mean Trial Duration by Model"
          subtitle="Average seconds per trial (fit + validation)"
          xLabel="Algorithm"
          yLabel="Seconds"
          items={durationItems}
        />
      </div>

      <div className="opt-chart-grid">
        {comparison.length > 0 && !hasNegativeComparison ? (
          <BarHistogramChart
            title="Default vs. Optimized vs. Baseline"
            subtitle={`Cross-validation ${primaryMetric} (${direction})`}
            mode="grouped"
            categories={comparison.map((c) => c.display_name || c.model_id)}
            series={[
              {
                name: "Default",
                values: comparison.map((c) => Number(c.default_score ?? 0)),
              },
              {
                name: "Optimized",
                values: comparison.map((c) => Number(c.optimized_score ?? 0)),
              },
              {
                name: "Baseline",
                values: comparison.map((c) => Number(c.baseline_score ?? 0)),
              },
            ]}
            yLabel={primaryMetric}
          />
        ) : (
          <div className="opt-chart-card">
            <h3 style={{ margin: 0 }}>Default vs. Optimized vs. Baseline</h3>
            <p className="muted" style={{ margin: 0 }}>
              Signed metric comparison (including negative values such as R²) is shown in exact
              numerical form in the comparison table above.
            </p>
          </div>
        )}

        {foldItems.length > 0 && !foldItems.some((f) => f.value < 0) ? (
          <BarHistogramChart
            title={`Validation Fold Stability (Trial #${focusTrial?.trial_number ?? "—"})`}
            subtitle={`${focusTrial?.display_name || ""} — ${primaryMetric} across CV folds`}
            xLabel="Fold"
            yLabel={primaryMetric}
            items={foldItems}
          />
        ) : (
          <div className="opt-chart-card">
            <h3 style={{ margin: 0 }}>Validation Fold Stability</h3>
            <p className="muted" style={{ margin: 0 }}>
              {foldItems.length === 0
                ? "Select a completed trial with fold results to inspect cross-validation stability."
                : "Inspect exact signed per-fold scores in the Trial Detail panel."}
            </p>
          </div>
        )}
      </div>
    </section>
  );
}

export default OptimizationChartsPanel;
