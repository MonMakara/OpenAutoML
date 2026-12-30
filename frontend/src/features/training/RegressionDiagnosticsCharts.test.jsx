import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import RegressionDiagnosticsCharts from "./RegressionDiagnosticsCharts.jsx";

describe("RegressionDiagnosticsCharts", () => {
  it("renders actual vs predicted, residual vs predicted, residual histogram, and sampling disclosure", () => {
    const diagnostics = {
      available: true,
      evaluation_source: "cross_validation",
      residual_definition: "actual - predicted",
      original_observation_count: 1200,
      displayed_observation_count: 500,
      sampled: true,
      is_repeated_cv: true,
      repeat_handling_note:
        "Repeated cross-validation predictions were averaged per unique observation.",
      residual_summary: {
        count: 1200,
        mean: 0.012,
        std: 1.45,
        min: -4.2,
        q1: -0.9,
        median: 0.02,
        q3: 0.95,
        max: 4.5,
        abs_max: 4.5,
      },
      actual_vs_predicted: [
        { actual: 10.0, predicted: 9.8 },
        { actual: 20.0, predicted: 21.1 },
        { actual: 30.0, predicted: 29.5 },
      ],
      ideal_line: { min: 9.8, max: 30.0 },
      residual_vs_predicted: [
        { predicted: 9.8, residual: 0.2 },
        { predicted: 21.1, residual: -1.1 },
        { predicted: 29.5, residual: 0.5 },
      ],
      zero_reference: 0.0,
      residual_histogram: [
        { label: "-2 to 0", bin_start: -2, bin_end: 0, count: 600 },
        { label: "0 to 2", bin_start: 0, bin_end: 2, count: 600 },
      ],
      disclaimer:
        "Basic validation residual diagnostics computed strictly from validation predictions; do not imply causality.",
    };

    render(
      <RegressionDiagnosticsCharts diagnostics={diagnostics} modelLabel="Ridge Regression" />
    );

    expect(
      screen.getByRole("heading", { name: /Basic Validation Residual Diagnostics/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/500 of 1200/i)).toBeInTheDocument();
    expect(screen.getByText(/Repeated CV Handling:/i)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Actual vs\. Predicted/i })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Residual vs\. Predicted/i })).toBeInTheDocument();
    expect(screen.getByText(/Residual Distribution/i)).toBeInTheDocument();
    expect(screen.getByText(/do not imply causality/i)).toBeInTheDocument();
  });

  it("handles unavailable diagnostics gracefully", () => {
    render(
      <RegressionDiagnosticsCharts
        diagnostics={{ available: false, reason: "Candidate failed during CV." }}
      />
    );
    expect(screen.getByText(/Candidate failed during CV\./i)).toBeInTheDocument();
  });
});
