import { useCallback, useEffect, useState } from "react";

import { fetchEdaBivariate } from "../../services/edaApi.js";
import BarHistogramChart from "./charts/BarHistogramChart.jsx";
import BoxPlotChart from "./charts/BoxPlotChart.jsx";
import ScatterLineChart from "./charts/ScatterLineChart.jsx";

const DEFAULT_API = { fetchEdaBivariate };

function RelationshipsPanel({ datasetId, columns, api = DEFAULT_API }) {
  const defaultX = columns[0]?.name || "";
  const defaultY = columns[1]?.name || "";
  const [xColumn, setXColumn] = useState(defaultX);
  const [yColumn, setYColumn] = useState(defaultY);
  const [chartType, setChartType] = useState("");
  const [aggregation, setAggregation] = useState("mean");
  const [timeInterval, setTimeInterval] = useState("auto");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadBivariate = useCallback(
    async (signal) => {
      if (!xColumn || !yColumn) return;
      if (xColumn === yColumn) {
        setError("Select two different columns to explore their relationship.");
        setResult(null);
        return;
      }
      setLoading(true);
      setError("");
      try {
        const data = await api.fetchEdaBivariate(
          datasetId,
          {
            x_column: xColumn,
            y_column: yColumn,
            aggregation,
            time_interval: timeInterval,
          },
          { signal }
        );
        setResult(data.result);
        setChartType((prev) =>
          data.result?.compatible_charts?.includes(prev)
            ? prev
            : data.result?.default_chart || ""
        );
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load bivariate relationship.");
        setResult(null);
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [aggregation, api, datasetId, timeInterval, xColumn, yColumn]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadBivariate(controller.signal);
    return () => controller.abort();
  }, [loadBivariate]);

  function handleReset() {
    setXColumn(defaultX);
    setYColumn(defaultY);
    setAggregation("mean");
    setTimeInterval("auto");
    setChartType("");
  }

  if (columns.length < 2) {
    return (
      <section className="card">
        <p className="muted">At least two columns are required for bivariate relationship analysis.</p>
      </section>
    );
  }

  const compatibleCharts = result?.compatible_charts || [];

  // Transform categorical vs categorical cells into multi-series chart data.
  let catSeries = [];
  if (result?.relationship_type === "categorical_vs_categorical") {
    const xCats = result.x_categories || [];
    const yCats = result.y_categories || [];
    const lookup = new Map((result.cells || []).map((c) => [`${c.x}\0${c.y}`, c.count]));
    catSeries = yCats.map((yVal) => ({
      name: yVal,
      values: xCats.map((xVal) => lookup.get(`${xVal}\0${yVal}`) ?? 0),
    }));
  }

  return (
    <div className="stack">
      <div className="eda-controls" aria-label="Bivariate relationship controls">
        <div className="eda-control-group">
          <label htmlFor="eda-biv-x">First Column (X)</label>
          <select id="eda-biv-x" value={xColumn} onChange={(e) => setXColumn(e.target.value)}>
            {columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.detected_type})
              </option>
            ))}
          </select>
        </div>

        <div className="eda-control-group">
          <label htmlFor="eda-biv-y">Second Column (Y)</label>
          <select id="eda-biv-y" value={yColumn} onChange={(e) => setYColumn(e.target.value)}>
            {columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.detected_type})
              </option>
            ))}
          </select>
        </div>

        {compatibleCharts.length > 1 && (
          <div className="eda-control-group">
            <label htmlFor="eda-biv-chart">Chart Type</label>
            <select
              id="eda-biv-chart"
              value={chartType}
              onChange={(e) => setChartType(e.target.value)}
            >
              {compatibleCharts.map((ct) => (
                <option key={ct} value={ct}>
                  {ct.replaceAll("_", " ")}
                </option>
              ))}
            </select>
          </div>
        )}

        {result?.relationship_type === "datetime_vs_numerical" && (
          <>
            <div className="eda-control-group">
              <label htmlFor="eda-biv-agg">Aggregation</label>
              <select
                id="eda-biv-agg"
                value={aggregation}
                onChange={(e) => setAggregation(e.target.value)}
              >
                <option value="mean">Mean</option>
                <option value="median">Median</option>
                <option value="sum">Sum</option>
                <option value="min">Min</option>
                <option value="max">Max</option>
              </select>
            </div>
            <div className="eda-control-group">
              <label htmlFor="eda-biv-interval">Time Interval</label>
              <select
                id="eda-biv-interval"
                value={timeInterval}
                onChange={(e) => setTimeInterval(e.target.value)}
              >
                <option value="auto">Auto</option>
                <option value="day">Day</option>
                <option value="week">Week</option>
                <option value="month">Month</option>
                <option value="year">Year</option>
              </select>
            </div>
          </>
        )}

        <button type="button" className="btn btn-secondary btn-sm" onClick={handleReset}>
          Reset Settings
        </button>
      </div>

      {loading && (
        <section className="card" role="status">
          <p className="muted">Computing relationship analysis...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
        </div>
      )}

      {!loading && !error && result && (
        <>
          {result.relationship_type === "numerical_vs_numerical" && (
            <>
              <div className="eda-stats-grid">
                <div className="eda-stat-tile">
                  <div className="eda-stat-label">Valid Pairs</div>
                  <div className="eda-stat-value">{result.valid_count?.toLocaleString()}</div>
                </div>
                <div className="eda-stat-tile">
                  <div className="eda-stat-label">Pearson r</div>
                  <div className="eda-stat-value">{result.pearson_correlation ?? "N/A"}</div>
                </div>
                <div className="eda-stat-tile">
                  <div className="eda-stat-label">Spearman ρ</div>
                  <div className="eda-stat-value">{result.spearman_correlation ?? "N/A"}</div>
                </div>
              </div>
              <ScatterLineChart
                title={`Scatter Plot — ${result.x_column} vs ${result.y_column}`}
                xLabel={result.x_column}
                yLabel={result.y_column}
                mode="scatter"
                points={result.points || []}
                sampling={result.sampling}
              />
            </>
          )}

          {result.relationship_type === "numerical_vs_categorical" &&
            chartType === "grouped_box_plot" && (
              <BoxPlotChart
                title={`Grouped Box Plots — ${result.numerical_column} by ${result.categorical_column}`}
                subtitle={`Showing ${result.groups?.length || 0} of ${result.total_groups || 0} group(s)`}
                valueLabel={result.numerical_column}
                boxes={(result.groups || []).map((g) => ({
                  label: g.group,
                  count: g.count,
                  min: g.min,
                  whisker_low: g.lower_whisker,
                  q1: g.q1,
                  median: g.median,
                  q3: g.q3,
                  whisker_high: g.upper_whisker,
                  max: g.max,
                }))}
              />
            )}

          {result.relationship_type === "numerical_vs_categorical" &&
            chartType === "grouped_bar_chart" && (
              <BarHistogramChart
                title={`Group Means — ${result.numerical_column} by ${result.categorical_column}`}
                xLabel={result.categorical_column}
                yLabel={`Mean ${result.numerical_column}`}
                mode="bar"
                items={(result.groups || []).map((g) => ({
                  label: g.group,
                  value: g.mean ?? 0,
                  detail: `median=${g.median}, n=${g.count}`,
                }))}
              />
            )}

          {result.relationship_type === "categorical_vs_categorical" && (
            <BarHistogramChart
              title={`Contingency Chart — ${result.x_column} vs ${result.y_column}`}
              subtitle={`Valid pairs: ${result.valid_count?.toLocaleString()}`}
              xLabel={result.x_column}
              yLabel="Count"
              mode={chartType === "grouped_bar_chart" ? "grouped" : "stacked"}
              categories={result.x_categories || []}
              series={catSeries}
            />
          )}

          {result.relationship_type === "datetime_vs_numerical" && (
            <ScatterLineChart
              title={`Time Trend — ${result.aggregation}(${result.numerical_column}) over ${result.datetime_column}`}
              subtitle={`Interval: ${result.interval} · Valid pairs: ${result.valid_count}`}
              xLabel={result.datetime_column}
              yLabel={`${result.aggregation} (${result.numerical_column})`}
              mode="line"
              points={(result.points || []).map((p) => ({
                label: p.period,
                y: p.value,
                count: p.count,
              }))}
            />
          )}

          {result.note && <div className="eda-note-box">{result.note}</div>}
        </>
      )}
    </div>
  );
}

export default RelationshipsPanel;
