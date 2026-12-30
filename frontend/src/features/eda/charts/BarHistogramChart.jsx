import { useState } from "react";

// Accessible colorblind-friendly palette (Okabe-Ito inspired).
const SERIES_COLORS = [
  "#2563eb",
  "#d97706",
  "#059669",
  "#7c3aed",
  "#db2777",
  "#0891b2",
  "#65a30d",
  "#ea580c",
];

function truncateLabel(text, maxLen = 14) {
  const s = String(text ?? "");
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

/**
 * Reusable accessible SVG Bar / Histogram / Grouped Bar / Stacked Bar chart.
 *
 * Props:
 * - title, subtitle, xLabel, yLabel
 * - mode: "bar" | "histogram" | "grouped" | "stacked"
 * - items: [{ label, value, percentage?, detail? }] (for "bar" / "histogram")
 * - categories: string[], series: [{ name, values: number[] }] (for "grouped" / "stacked")
 */
function BarHistogramChart({
  title,
  subtitle = "",
  xLabel = "",
  yLabel = "Count",
  mode = "bar",
  items = [],
  categories = [],
  series = [],
}) {
  const [hoveredText, setHoveredText] = useState("");

  const isMultiSeries = mode === "grouped" || mode === "stacked";
  const isEmpty = isMultiSeries
    ? categories.length === 0 || series.length === 0
    : items.length === 0;

  if (isEmpty) {
    return (
      <div className="eda-chart-card">
        <div className="eda-chart-header">
          <h3 className="eda-chart-title">{title}</h3>
        </div>
        <p className="muted">No data available to display for this chart.</p>
      </div>
    );
  }

  const width = 680;
  const height = 280;
  const pad = { top: 20, right: 20, bottom: 64, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  let maxVal = 0;
  if (!isMultiSeries) {
    maxVal = Math.max(...items.map((d) => Number(d.value) || 0), 1);
  } else if (mode === "stacked") {
    maxVal = Math.max(
      ...categories.map((_, cIdx) =>
        series.reduce((acc, s) => acc + (Number(s.values[cIdx]) || 0), 0)
      ),
      1
    );
  } else {
    maxVal = Math.max(
      ...series.flatMap((s) => s.values.map((v) => Number(v) || 0)),
      1
    );
  }

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => ({
    value: Math.round(maxVal * frac * 100) / 100,
    y: pad.top + plotH * (1 - frac),
  }));

  return (
    <div className="eda-chart-card">
      <div className="eda-chart-header">
        <h3 className="eda-chart-title">{title}</h3>
        {subtitle && <p className="eda-chart-subtitle">{subtitle}</p>}
      </div>

      {isMultiSeries && (
        <div className="type-pills" aria-label="Chart legend">
          {series.map((s, idx) => (
            <span key={s.name} className="format-pill">
              <span
                aria-hidden="true"
                style={{
                  display: "inline-block",
                  width: 10,
                  height: 10,
                  borderRadius: 2,
                  background: SERIES_COLORS[idx % SERIES_COLORS.length],
                  marginRight: 6,
                }}
              />
              {s.name}
            </span>
          ))}
        </div>
      )}

      <div className="eda-svg-wrapper">
        <svg
          className="eda-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={title}
        >
          {yTicks.map((tick, idx) => (
            <g key={idx}>
              <line
                x1={pad.left}
                x2={pad.left + plotW}
                y1={tick.y}
                y2={tick.y}
                stroke="#e2e8f0"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={tick.y + 4}
                textAnchor="end"
                fontSize="11"
                fill="#475569"
              >
                {tick.value}
              </text>
            </g>
          ))}

          {!isMultiSeries &&
            items.map((item, idx) => {
              const slotW = plotW / items.length;
              const gap = mode === "histogram" ? 2 : Math.min(8, slotW * 0.2);
              const barW = Math.max(4, slotW - gap);
              const val = Number(item.value) || 0;
              const barH = (val / maxVal) * plotH;
              const x = pad.left + idx * slotW + gap / 2;
              const y = pad.top + plotH - barH;
              const tip = `${item.label}: ${val}${
                item.percentage !== undefined ? ` (${item.percentage}%)` : ""
              }${item.detail ? ` — ${item.detail}` : ""}`;
              const showLabel =
                items.length <= 12 || idx % Math.ceil(items.length / 10) === 0;

              return (
                <g key={`${item.label}-${idx}`}>
                  <rect
                    x={x}
                    y={y}
                    width={barW}
                    height={barH}
                    rx={mode === "histogram" ? 1 : 3}
                    fill={item.color || SERIES_COLORS[0]}
                    tabIndex={0}
                    aria-label={tip}
                    onMouseEnter={() => setHoveredText(tip)}
                    onFocus={() => setHoveredText(tip)}
                  >
                    <title>{tip}</title>
                  </rect>
                  {showLabel && (
                    <text
                      x={x + barW / 2}
                      y={pad.top + plotH + 16}
                      textAnchor="middle"
                      fontSize="10"
                      fill="#334155"
                    >
                      {truncateLabel(item.label, items.length > 8 ? 10 : 14)}
                    </text>
                  )}
                </g>
              );
            })}

          {mode === "grouped" &&
            categories.map((cat, cIdx) => {
              const groupW = plotW / categories.length;
              const innerW = Math.max(groupW - 10, 8);
              const barW = Math.max(4, innerW / series.length - 2);
              const groupX = pad.left + cIdx * groupW + 5;

              return (
                <g key={`${cat}-${cIdx}`}>
                  {series.map((s, sIdx) => {
                    const val = Number(s.values[cIdx]) || 0;
                    const barH = (val / maxVal) * plotH;
                    const x = groupX + sIdx * (innerW / series.length);
                    const y = pad.top + plotH - barH;
                    const tip = `${cat} / ${s.name}: ${val}`;
                    return (
                      <rect
                        key={s.name}
                        x={x}
                        y={y}
                        width={barW}
                        height={barH}
                        rx="2"
                        fill={SERIES_COLORS[sIdx % SERIES_COLORS.length]}
                        tabIndex={0}
                        aria-label={tip}
                        onMouseEnter={() => setHoveredText(tip)}
                        onFocus={() => setHoveredText(tip)}
                      >
                        <title>{tip}</title>
                      </rect>
                    );
                  })}
                  <text
                    x={groupX + innerW / 2}
                    y={pad.top + plotH + 16}
                    textAnchor="middle"
                    fontSize="10"
                    fill="#334155"
                  >
                    {truncateLabel(cat, 12)}
                  </text>
                </g>
              );
            })}

          {mode === "stacked" &&
            categories.map((cat, cIdx) => {
              const groupW = plotW / categories.length;
              const barW = Math.max(8, groupW - 14);
              const x = pad.left + cIdx * groupW + (groupW - barW) / 2;
              let runningVal = 0;

              return (
                <g key={`${cat}-${cIdx}`}>
                  {series.map((s, sIdx) => {
                    const val = Number(s.values[cIdx]) || 0;
                    const segH = (val / maxVal) * plotH;
                    const y = pad.top + plotH - ((runningVal + val) / maxVal) * plotH;
                    runningVal += val;
                    const tip = `${cat} / ${s.name}: ${val}`;
                    return (
                      <rect
                        key={s.name}
                        x={x}
                        y={y}
                        width={barW}
                        height={segH}
                        fill={SERIES_COLORS[sIdx % SERIES_COLORS.length]}
                        tabIndex={0}
                        aria-label={tip}
                        onMouseEnter={() => setHoveredText(tip)}
                        onFocus={() => setHoveredText(tip)}
                      >
                        <title>{tip}</title>
                      </rect>
                    );
                  })}
                  <text
                    x={x + barW / 2}
                    y={pad.top + plotH + 16}
                    textAnchor="middle"
                    fontSize="10"
                    fill="#334155"
                  >
                    {truncateLabel(cat, 12)}
                  </text>
                </g>
              );
            })}

          {xLabel && (
            <text
              x={pad.left + plotW / 2}
              y={height - 10}
              textAnchor="middle"
              fontSize="12"
              fontWeight="600"
              fill="#334155"
            >
              {xLabel}
            </text>
          )}
          {yLabel && (
            <text
              x={16}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              fontSize="12"
              fontWeight="600"
              fill="#334155"
              transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
            >
              {yLabel}
            </text>
          )}
        </svg>
      </div>

      <div className="eda-tooltip-bar" aria-live="polite">
        {hoveredText || "Hover or focus any bar to inspect exact values."}
      </div>

      <details className="eda-table-fallback">
        <summary>View chart data as table</summary>
        <div className="table-scroll">
          {!isMultiSeries ? (
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">{xLabel || "Category / Bin"}</th>
                  <th scope="col">{yLabel || "Value"}</th>
                  {items.some((i) => i.percentage !== undefined) && <th scope="col">Percent</th>}
                </tr>
              </thead>
              <tbody>
                {items.map((item, idx) => (
                  <tr key={`${item.label}-${idx}`}>
                    <td>{item.label}</td>
                    <td>{item.value}</td>
                    {items.some((i) => i.percentage !== undefined) && (
                      <td>{item.percentage !== undefined ? `${item.percentage}%` : "—"}</td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">{xLabel || "Category"}</th>
                  {series.map((s) => (
                    <th key={s.name} scope="col">
                      {s.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {categories.map((cat, cIdx) => (
                  <tr key={`${cat}-${cIdx}`}>
                    <td>{cat}</td>
                    {series.map((s) => (
                      <td key={s.name}>{s.values[cIdx] ?? 0}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </details>
    </div>
  );
}

export default BarHistogramChart;
