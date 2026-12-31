import React from "react";

const MAX_BARS = 15;
const MAX_BEESWARM_POINTS = 100;

export function ImportanceBarChart({ data }) {
  if (!data) return null;
  const isPerm = data.method === "permutation_importance";
  const rawItems = isPerm
    ? data.importances || []
    : data.original_features || data.transformed_features || [];
  const items = rawItems.slice(0, MAX_BARS);
  if (items.length === 0) return <p className="xai-meta-note">No importance entries to plot.</p>;

  const values = items.map((it) =>
    Number(isPerm ? it.importance_mean : it.normalized_importance ?? it.importance ?? 0)
  );
  const maxVal = Math.max(...values.map((v) => Math.abs(v)), 1e-6);
  const width = 620;
  const rowH = 28;
  const height = items.length * rowH + 40;
  const labelW = 160;
  const barAreaW = 360;

  return (
    <div className="xai-chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ maxWidth: `${width}px` }}
        role="img"
        aria-label={`${data.display_name || data.method} bar chart`}
      >
        <title>{`${data.display_name || data.method} (${data.metric || data.importance_definition || "score"})`}</title>
        {items.map((it, idx) => {
          const val = values[idx];
          const barW = (Math.abs(val) / maxVal) * barAreaW;
          const y = 20 + idx * rowH;
          const std = isPerm ? Number(it.importance_std || 0) : 0;
          const stdW = (std / maxVal) * barAreaW;
          return (
            <g key={`${it.feature}-${idx}`}>
              <text x={labelW - 8} y={y + 15} textAnchor="end" fontSize="12" fill="#1e293b">
                {String(it.feature).slice(0, 22)}
              </text>
              <rect
                x={labelW}
                y={y + 3}
                width={Math.max(2, barW)}
                height={18}
                rx={3}
                fill={val >= 0 ? "#2563eb" : "#dc2626"}
              />
              {isPerm && stdW > 0 && (
                <line
                  x1={Math.max(labelW, labelW + barW - stdW)}
                  x2={labelW + barW + stdW}
                  y1={y + 12}
                  y2={y + 12}
                  stroke="#0f172a"
                  strokeWidth="1.5"
                />
              )}
              <text x={labelW + barW + 8} y={y + 15} fontSize="11" fill="#334155">
                {val.toFixed(4)}
                {isPerm ? ` (±${std.toFixed(3)})` : ""}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="xai-meta-note">
        Output space: {data.metric ? `metric_delta:${data.metric}` : data.importance_definition}.{" "}
        {(data.limitations || [])[0] || ""}
      </p>
    </div>
  );
}

export function SignedCoefficientChart({ data }) {
  if (!data || !Array.isArray(data.coefficients)) return null;
  const items = data.coefficients.slice(0, MAX_BARS);
  if (items.length === 0) return null;

  const maxAbs = Math.max(...items.map((c) => Math.abs(Number(c.coefficient || 0))), 1e-6);
  const width = 640;
  const rowH = 28;
  const height = items.length * rowH + 40;
  const labelW = 170;
  const halfW = 180;
  const centerX = labelW + halfW;

  return (
    <div className="xai-chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ maxWidth: `${width}px` }}
        role="img"
        aria-label="Linear model signed coefficients chart"
      >
        <title>{`Linear Coefficients (${data.output_space})`}</title>
        <line x1={centerX} x2={centerX} y1={10} y2={height - 15} stroke="#94a3b8" strokeWidth="1" />
        {items.map((c, idx) => {
          const val = Number(c.coefficient || 0);
          const barW = (Math.abs(val) / maxAbs) * (halfW - 20);
          const x = val >= 0 ? centerX : centerX - barW;
          const y = 20 + idx * rowH;
          return (
            <g key={`${c.feature}-${idx}`}>
              <text x={labelW - 8} y={y + 15} textAnchor="end" fontSize="12" fill="#1e293b">
                {String(c.feature).slice(0, 22)}
              </text>
              <rect
                x={x}
                y={y + 3}
                width={Math.max(2, barW)}
                height={18}
                rx={3}
                fill={val >= 0 ? "#16a34a" : "#dc2626"}
              />
              <text
                x={val >= 0 ? centerX + barW + 6 : centerX - barW - 6}
                y={y + 15}
                textAnchor={val >= 0 ? "start" : "end"}
                fontSize="11"
                fill="#334155"
              >
                {val.toFixed(4)}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="xai-meta-note">
        Output space: {data.output_space}
        {data.target_class ? ` · Class: ${data.target_class}` : ""}
      </p>
    </div>
  );
}

export function ShapSummaryChart({ data }) {
  if (!data || !Array.isArray(data.beeswarm)) return null;
  const rows = data.beeswarm.slice(0, MAX_BARS);
  if (rows.length === 0) return null;

  const allVals = rows.flatMap((r) => (r.points || []).map((p) => Number(p.shap_value || 0)));
  const maxAbs = Math.max(...allVals.map((v) => Math.abs(v)), 1e-6);
  const width = 640;
  const rowH = 30;
  const height = rows.length * rowH + 40;
  const labelW = 170;
  const halfW = 190;
  const centerX = labelW + halfW;

  return (
    <div className="xai-chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ maxWidth: `${width}px` }}
        role="img"
        aria-label="SHAP summary beeswarm chart"
      >
        <title>{`SHAP Summary (${data.output_space})`}</title>
        <line x1={centerX} x2={centerX} y1={10} y2={height - 15} stroke="#94a3b8" strokeWidth="1" />
        {rows.map((r, idx) => {
          const yCenter = 28 + idx * rowH;
          const pts = (r.points || []).slice(0, MAX_BEESWARM_POINTS);
          return (
            <g key={`${r.feature}-${idx}`}>
              <text x={labelW - 8} y={yCenter + 4} textAnchor="end" fontSize="12" fill="#1e293b">
                {String(r.feature).slice(0, 22)}
              </text>
              {pts.map((p, pIdx) => {
                const sv = Number(p.shap_value || 0);
                const cx = centerX + (sv / maxAbs) * (halfW - 16);
                const jitter = ((pIdx % 5) - 2) * 2.5;
                const norm = Number(p.normalized_feature_value ?? 0.5);
                const color = norm >= 0.5 ? "#dc2626" : "#2563eb";
                return (
                  <circle
                    key={pIdx}
                    cx={cx}
                    cy={yCenter + jitter}
                    r={3.2}
                    fill={color}
                    fillOpacity={0.75}
                  />
                );
              })}
            </g>
          );
        })}
      </svg>
      <p className="xai-meta-note">
        Explainer: {data.explainer_type} · Output space: {data.output_space} · Background:{" "}
        {data.background_sample_size} rows · Explained: {data.explained_count} rows
      </p>
    </div>
  );
}

export function LocalWaterfallChart({ data }) {
  if (!data || !data.waterfall || !Array.isArray(data.waterfall.steps)) return null;
  const steps = data.waterfall.steps.slice(0, MAX_BARS);
  if (steps.length === 0) return null;

  const maxAbs = Math.max(...steps.map((s) => Math.abs(Number(s.contribution || 0))), 1e-6);
  const width = 620;
  const rowH = 28;
  const height = steps.length * rowH + 40;
  const labelW = 170;
  const halfW = 170;
  const centerX = labelW + halfW;

  return (
    <div className="xai-chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ maxWidth: `${width}px` }}
        role="img"
        aria-label="Local prediction contribution waterfall chart"
      >
        <title>{`Local Prediction Contributions (${data.output_space})`}</title>
        <line x1={centerX} x2={centerX} y1={10} y2={height - 15} stroke="#94a3b8" strokeWidth="1" />
        {steps.map((s, idx) => {
          const val = Number(s.contribution || 0);
          const barW = (Math.abs(val) / maxAbs) * (halfW - 20);
          const x = val >= 0 ? centerX : centerX - barW;
          const y = 20 + idx * rowH;
          return (
            <g key={`${s.feature}-${idx}`}>
              <text x={labelW - 8} y={y + 15} textAnchor="end" fontSize="12" fill="#1e293b">
                {String(s.feature).slice(0, 22)}
              </text>
              <rect
                x={x}
                y={y + 3}
                width={Math.max(2, barW)}
                height={18}
                rx={3}
                fill={val >= 0 ? "#16a34a" : "#dc2626"}
              />
              <text
                x={val >= 0 ? centerX + barW + 6 : centerX - barW - 6}
                y={y + 15}
                textAnchor={val >= 0 ? "start" : "end"}
                fontSize="11"
                fill="#334155"
              >
                {val >= 0 ? `+${val.toFixed(4)}` : val.toFixed(4)}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="xai-meta-note">
        Base value: {Number(data.base_value).toFixed(4)} → Explained output:{" "}
        {Number(data.explained_output_value).toFixed(4)} ({data.output_space})
      </p>
    </div>
  );
}

export function PartialDependenceChart({ data }) {
  if (!data) return null;
  if (data.kind === "2d_numeric") {
    return (
      <p className="xai-meta-note">
        2D Partial Dependence ({(data.features || []).join(" × ")}) evaluated on{" "}
        {data.reference_sample_size} reference rows ({data.output_space}).
      </p>
    );
  }
  const grid = data.grid_values || [];
  const preds = data.average_predictions || [];
  if (grid.length === 0 || preds.length === 0) return null;

  const minP = Math.min(...preds);
  const maxP = Math.max(...preds);
  const spanP = maxP - minP || 1;
  const width = 560;
  const height = 220;
  const padL = 55;
  const padR = 20;
  const padT = 20;
  const padB = 35;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const pts = preds.map((p, idx) => {
    const x = padL + (preds.length === 1 ? plotW / 2 : (idx / (preds.length - 1)) * plotW);
    const y = padT + plotH - ((p - minP) / spanP) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  return (
    <div className="xai-chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ maxWidth: `${width}px` }}
        role="img"
        aria-label={`Partial dependence plot for ${(data.features || [])[0]}`}
      >
        <title>{`Partial Dependence: ${(data.features || [])[0]} (${data.output_space})`}</title>
        <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={pts.join(" ")} />
        <text x={padL} y={height - 10} fontSize="11" fill="#475569">
          {String(grid[0])}
        </text>
        <text x={width - padR} y={height - 10} textAnchor="end" fontSize="11" fill="#475569">
          {String(grid[grid.length - 1])}
        </text>
      </svg>
      <p className="xai-meta-note">
        Reference sample: {data.reference_sample_size} rows ({data.reference_partition}) · Output
        space: {data.output_space}
      </p>
    </div>
  );
}

export function IcePlotChart({ data }) {
  if (!data || !Array.isArray(data.curves)) return null;
  const curves = data.curves;
  const pdp = data.pdp_curve || [];
  if (curves.length === 0 || pdp.length === 0) return null;

  const allY = [...pdp, ...curves.flatMap((c) => c.values || [])];
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const spanY = maxY - minY || 1;
  const width = 560;
  const height = 220;
  const padL = 55;
  const padR = 20;
  const padT = 20;
  const padB = 35;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const toPoints = (vals) =>
    vals
      .map((v, idx) => {
        const x = padL + (vals.length === 1 ? plotW / 2 : (idx / (vals.length - 1)) * plotW);
        const y = padT + plotH - ((v - minY) / spanY) * plotH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <div className="xai-chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ maxWidth: `${width}px` }}
        role="img"
        aria-label={`ICE plot for ${data.feature}`}
      >
        <title>{`ICE Curves: ${data.feature} (${data.output_space})`}</title>
        {curves.map((c, idx) => (
          <polyline
            key={c.observation_index ?? idx}
            fill="none"
            stroke="#94a3b8"
            strokeOpacity={0.55}
            strokeWidth="1.2"
            points={toPoints(c.values || [])}
          />
        ))}
        <polyline fill="none" stroke="#dc2626" strokeWidth="2.8" points={toPoints(pdp)} />
      </svg>
      <p className="xai-meta-note">
        Sampled curves: {data.sample_size} of {data.original_count} ({data.partition}) ·{" "}
        {data.centered ? "Centered (c-ICE)" : "Uncentered"} · Output space: {data.output_space}
      </p>
    </div>
  );
}

export function ExplainabilityChartView({ sectionKey, payload }) {
  if (!payload) return null;
  if (sectionKey === "importance") {
    return (
      <>
        {payload.permutation_importance && (
          <ImportanceBarChart data={payload.permutation_importance} />
        )}
        {payload.native_importance && <ImportanceBarChart data={payload.native_importance} />}
        {payload.linear_coefficients && <SignedCoefficientChart data={payload.linear_coefficients} />}
      </>
    );
  }
  if (sectionKey === "shap") return <ShapSummaryChart data={payload} />;
  if (sectionKey === "local") return <LocalWaterfallChart data={payload} />;
  if (sectionKey === "pdp") return <PartialDependenceChart data={payload} />;
  if (sectionKey === "ice") return <IcePlotChart data={payload} />;
  return null;
}
