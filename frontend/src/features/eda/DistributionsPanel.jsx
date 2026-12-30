import { useCallback, useEffect, useState } from "react";

import { fetchEdaUnivariate } from "../../services/edaApi.js";
import BarHistogramChart from "./charts/BarHistogramChart.jsx";
import BoxPlotChart from "./charts/BoxPlotChart.jsx";
import ScatterLineChart from "./charts/ScatterLineChart.jsx";

const DEFAULT_API = { fetchEdaUnivariate };

function DistributionsPanel({ datasetId, columns, api = DEFAULT_API }) {
  const firstCol = columns[0]?.name || "";
  const [selectedColumn, setSelectedColumn] = useState(firstCol);
  const [chartType, setChartType] = useState("");
  const [bins, setBins] = useState(15);
  const [topN, setTopN] = useState(15);
  const [timeInterval, setTimeInterval] = useState("auto");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const activeColMeta = columns.find((c) => c.name === selectedColumn);

  const loadUnivariate = useCallback(
    async (signal) => {
      if (!selectedColumn) return;
      setLoading(true);
      setError("");
      try {
        const payload = {
          column: selectedColumn,
          top_n: Number(topN) || 15,
          time_interval: timeInterval,
        };
        if (activeColMeta?.detected_type === "numerical") {
          payload.bins = Number(bins) || 15;
        }
        const data = await api.fetchEdaUnivariate(datasetId, payload, { signal });
        setResult(data.result);
        setChartType((prev) =>
          data.result?.compatible_charts?.includes(prev)
            ? prev
            : data.result?.default_chart || ""
        );
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load univariate distribution.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [activeColMeta?.detected_type, api, bins, datasetId, selectedColumn, timeInterval, topN]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadUnivariate(controller.signal);
    return () => controller.abort();
  }, [loadUnivariate]);

  function handleReset() {
    setSelectedColumn(firstCol);
    setBins(15);
    setTopN(15);
    setTimeInterval("auto");
    setChartType("");
  }

  if (!columns.length) {
    return (
      <section className="card">
        <p className="muted">No columns available for univariate distribution analysis.</p>
      </section>
    );
  }

  const compatibleCharts = result?.compatible_charts || [];

  return (
    <div className="stack">
      <div className="eda-controls" aria-label="Distribution controls">
        <div className="eda-control-group">
          <label htmlFor="eda-uni-col">Column</label>
          <select
            id="eda-uni-col"
            value={selectedColumn}
            onChange={(e) => {
              setSelectedColumn(e.target.value);
              setChartType("");
            }}
          >
            {columns.map((col) => (
              <option key={col.name} value={col.name}>
                {col.name} ({col.detected_type})
              </option>
            ))}
          </select>
        </div>

        {compatibleCharts.length > 1 && (
          <div className="eda-control-group">
            <label htmlFor="eda-uni-chart">Chart Type</label>
            <select
              id="eda-uni-chart"
              value={chartType}
              onChange={(e) => setChartType(e.target.value)}
            >
              {compatibleCharts.map((ct) => (
                <option key={ct} value={ct}>
                  {ct.replace("_", " ")}
                </option>
              ))}
            </select>
          </div>
        )}

        {activeColMeta?.detected_type === "numerical" && (
          <div className="eda-control-group">
            <label htmlFor="eda-uni-bins">Histogram Bins (2–100)</label>
            <input
              id="eda-uni-bins"
              type="number"
              min={2}
              max={100}
              value={bins}
              onChange={(e) => setBins(Math.max(2, Math.min(100, Number(e.target.value) || 2)))}
            />
          </div>
        )}

        {["categorical", "text", "unknown"].includes(activeColMeta?.detected_type) && (
          <div className="eda-control-group">
            <label htmlFor="eda-uni-topn">Top Categories (2–50)</label>
            <input
              id="eda-uni-topn"
              type="number"
              min={2}
              max={50}
              value={topN}
              onChange={(e) => setTopN(Math.max(2, Math.min(50, Number(e.target.value) || 2)))}
            />
          </div>
        )}

        {activeColMeta?.detected_type === "datetime" && (
          <div className="eda-control-group">
            <label htmlFor="eda-uni-interval">Time Interval</label>
            <select
              id="eda-uni-interval"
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
        )}

        <button type="button" className="btn btn-secondary btn-sm" onClick={handleReset}>
          Reset Settings
        </button>
      </div>

      {loading && (
        <section className="card" role="status">
          <p className="muted">Computing distribution...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadUnivariate()}>
            Retry
          </button>
        </div>
      )}

      {!loading && !error && result && (
        <>
          {chartType === "histogram" && result.histogram && (
            <BarHistogramChart
              title={`Histogram — ${result.column}`}
              subtitle={`${result.histogram.bin_count} bin(s) · Missing: ${result.missing_count}`}
              xLabel={result.column}
              yLabel="Frequency"
              mode="histogram"
              items={(result.histogram.bins || []).map((b) => ({
                label: b.label,
                value: b.count,
                percentage: b.percentage,
              }))}
            />
          )}

          {chartType === "box_plot" && result.box_plot && (
            <BoxPlotChart
              title={`Box Plot — ${result.column}`}
              subtitle={`IQR: ${result.box_plot.iqr ?? "—"} · Outliers: ${result.box_plot.outlier_count ?? 0}`}
              valueLabel={result.column}
              boxes={[
                {
                  label: result.column,
                  min: result.box_plot.min,
                  whisker_low: result.box_plot.lower_whisker,
                  q1: result.box_plot.q1,
                  median: result.box_plot.median,
                  q3: result.box_plot.q3,
                  whisker_high: result.box_plot.upper_whisker,
                  max: result.box_plot.max,
                  outliers: result.box_plot.outlier_sample || [],
                },
              ]}
            />
          )}

          {chartType === "bar_chart" && result.bar_chart && (
            <BarHistogramChart
              title={`Category Distribution — ${result.column}`}
              subtitle={`Missing (excluded from bars): ${result.missing_count}`}
              xLabel={result.column}
              yLabel="Count"
              mode="bar"
              items={result.bar_chart.map((b) => ({
                label: b.label,
                value: b.count,
                percentage: b.percentage,
              }))}
            />
          )}

          {result.time_series && chartType === "line_chart" && (
            <ScatterLineChart
              title={`Observations Over Time — ${result.column}`}
              subtitle={`Interval: ${result.time_series.interval} · Missing: ${result.missing_count}`}
              xLabel="Period"
              yLabel="Count"
              mode="line"
              points={(result.time_series.points || []).map((p) => ({
                label: p.period,
                y: p.count,
              }))}
            />
          )}

          {result.time_series && chartType === "bar_chart" && !result.bar_chart && (
            <BarHistogramChart
              title={`Observations Over Time — ${result.column}`}
              subtitle={`Interval: ${result.time_series.interval}`}
              xLabel="Period"
              yLabel="Count"
              mode="bar"
              items={(result.time_series.points || []).map((p) => ({
                label: p.period,
                value: p.count,
              }))}
            />
          )}
        </>
      )}
    </div>
  );
}

export default DistributionsPanel;
