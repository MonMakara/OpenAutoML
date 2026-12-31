import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import RegressionEvaluationDashboard from "./RegressionEvaluationDashboard.jsx";

describe("RegressionEvaluationDashboard", () => {
  it("renders regression metrics including negative R², residual plots, Q-Q plot, target ranges, and largest errors", () => {
    const metricsData = {
      interpretation_note: "Lower RMSE and MAE indicate lower error; R² is not accuracy.",
      metrics: {
        rmse: { value: 2.5, direction: "minimize", unit: "USD", available: true, definition: "Root MSE" },
        r2: { value: -0.15, direction: "maximize", unit: "Dimensionless", available: true, definition: "R-squared" },
        mape: { value: null, direction: "minimize", unit: "%", available: false, unavailable_reason: "Zero target present." },
      },
    };
    const diagnosticsData = {
      residuals: {
        available: true,
        formula: "Residual = Actual - Predicted",
        total_observations: 100,
        displayed_observations: 100,
        sampling_method: "none",
        residual_summary: { mean: 0.1, median: 0.0, std: 2.4 },
        absolute_error_summary: { max: 8.5 },
        actual_vs_predicted: [{ actual: 10, predicted: 11 }, { actual: 20, predicted: 19 }],
        residual_vs_predicted: [{ predicted: 11, residual: -1 }, { predicted: 19, residual: 1 }],
        residual_histogram: [{ label: "-2 to 2", count: 100 }],
        absolute_error_histogram: [{ label: "0 to 2", count: 100 }],
      },
      advanced_residuals: {
        available: true,
        qq_plot: {
          available: true,
          points: [{ theoretical_quantile: -1, sample_quantile: -1 }, { theoretical_quantile: 1, sample_quantile: 1 }],
          caveat: "Residual normality is not a universal requirement.",
        },
        error_by_target_range: [{ range_label: "[10, 20]", count: 50, mae: 1.2, rmse: 1.8, mean_residual: 0.1 }],
        largest_errors: [{ row_index: 7, actual: 50, predicted: 41.5, residual: 8.5, absolute_error: 8.5 }],
      },
    };

    render(<RegressionEvaluationDashboard metricsData={metricsData} diagnosticsData={diagnosticsData} />);
    expect(screen.getByText("-0.1500")).toBeInTheDocument();
    expect(screen.getByText("Zero target present.")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Actual versus predicted scatter plot/i })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Residual versus predicted scatter plot/i })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Residual normal Q-Q plot/i })).toBeInTheDocument();
    expect(screen.getByText(/Largest Absolute Prediction Errors/i)).toBeInTheDocument();
  });
});
