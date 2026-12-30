import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import BarHistogramChart from "./charts/BarHistogramChart.jsx";
import BoxPlotChart from "./charts/BoxPlotChart.jsx";
import HeatmapChart from "./charts/HeatmapChart.jsx";
import ScatterLineChart from "./charts/ScatterLineChart.jsx";
import CorrelationPanel from "./CorrelationPanel.jsx";
import OutliersPanel from "./OutliersPanel.jsx";

describe("Reusable interactive EDA chart components", () => {
  it("renders histogram with accessible table fallback and escapes untrusted labels", () => {
    const { container } = render(
      <BarHistogramChart
        title="Category Counts"
        xLabel="Category"
        yLabel="Count"
        mode="bar"
        items={[
          { label: "<img src=x onerror=alert(1)>", value: 12, percentage: 60 },
          { label: "Normal", value: 8, percentage: 40 },
        ]}
      />
    );

    expect(screen.getByRole("img", { name: "Category Counts" })).toBeInTheDocument();
    expect(screen.getByText("View chart data as table")).toBeInTheDocument();
    expect(screen.getByText("<img src=x onerror=alert(1)>")).toBeInTheDocument();
    expect(container.querySelector("img")).toBeNull();
  });

  it("handles empty chart data gracefully across chart types", () => {
    render(<BarHistogramChart title="Empty Bars" items={[]} />);
    expect(screen.getByText(/No data available/i)).toBeInTheDocument();

    render(<BoxPlotChart title="Empty Box" boxes={[]} />);
    expect(screen.getByText(/No box plot statistics available/i)).toBeInTheDocument();

    render(<ScatterLineChart title="Empty Scatter" points={[]} />);
    expect(screen.getByText(/No points available/i)).toBeInTheDocument();

    render(<HeatmapChart title="Empty Heatmap" columns={[]} matrix={[]} />);
    expect(screen.getByText(/At least two numerical columns/i)).toBeInTheDocument();
  });

  it("renders correlation heatmap with numeric values and supports method toggle", async () => {
    const fetchEdaCorrelation = vi.fn().mockResolvedValue({
      result: {
        method: "pearson",
        threshold: 0.7,
        columns: ["a", "b"],
        matrix: {
          a: { a: 1.0, b: 0.92 },
          b: { a: 0.92, b: 1.0 },
        },
        pairwise_counts: {
          a: { a: 20, b: 20 },
          b: { a: 20, b: 20 },
        },
        high_correlations: [
          { column_a: "a", column_b: "b", correlation: 0.92, direction: "positive", valid_count: 20 },
        ],
        missing_value_handling: "Pairwise complete.",
        note: "Correlation does not imply causation.",
      },
    });

    render(<CorrelationPanel datasetId="ds-1" api={{ fetchEdaCorrelation }} />);
    await waitFor(() => {
      expect(screen.getAllByText("0.92").length).toBeGreaterThanOrEqual(2);
    });
    expect(fetchEdaCorrelation).toHaveBeenCalledTimes(1);

    fireEvent.change(screen.getByLabelText("Correlation Method"), {
      target: { value: "spearman" },
    });
    await waitFor(() => {
      expect(fetchEdaCorrelation).toHaveBeenCalledWith(
        "ds-1",
        { method: "spearman", threshold: 0.7 },
        expect.any(Object)
      );
    });
  });

  it("renders outlier detection panel and resets settings", async () => {
    const fetchEdaOutliers = vi.fn().mockResolvedValue({
      result: {
        method: "both",
        columns: [
          {
            column: "income",
            valid_finite_count: 50,
            iqr: {
              applicable: true,
              lower_bound: 10,
              upper_bound: 100,
              outlier_count: 2,
              outlier_percentage: 4.0,
            },
            zscore: {
              applicable: true,
              mean: 55,
              std: 15,
              outlier_count: 1,
              outlier_percentage: 2.0,
            },
            skewness_note: null,
          },
        ],
        limitations: {
          general: "Outliers are candidates for investigation.",
          iqr: "IQR note.",
          zscore: "Z-score note.",
        },
      },
    });

    render(<OutliersPanel datasetId="ds-1" api={{ fetchEdaOutliers }} />);
    await waitFor(() => {
      expect(screen.getByText("income")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText("Detection Method"), { target: { value: "iqr" } });
    await waitFor(() => {
      expect(screen.getByLabelText("Detection Method")).toHaveValue("iqr");
    });

    fireEvent.click(screen.getByRole("button", { name: "Reset Settings" }));
    expect(screen.getByLabelText("Detection Method")).toHaveValue("both");
  });
});
