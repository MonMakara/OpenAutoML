import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import InsightsPanel from "./InsightsPanel.jsx";
import TargetExplorationPanel from "./TargetExplorationPanel.jsx";

const COLUMNS = [
  { name: "age", detected_type: "numerical" },
  { name: "churn", detected_type: "categorical" },
];

describe("TargetExplorationPanel and InsightsPanel", () => {
  it("renders classification target summary, warnings, disclaimer, and glossary", async () => {
    const fetchEdaTarget = vi.fn().mockResolvedValue({
      result: {
        target_column: "churn",
        detected_type: "categorical",
        unique_count: 2,
        missing_count: 1,
        missing_percentage: 5.0,
        suggested_task_type: "classification",
        suggestion_rationale: "Categorical column with 2 distinct values.",
        suggestion_disclaimer:
          "Exploratory heuristic suggestion; does not guarantee predictive performance.",
        warnings: [
          {
            code: "severe_class_imbalance",
            severity: "medium",
            message: "Majority-to-minority ratio is 9:1.",
          },
        ],
        classification: {
          num_classes: 2,
          majority_class: { label: "no", count: 18, percentage: 90 },
          minority_class: { label: "yes", count: 2, percentage: 10 },
          imbalance_ratio: 9.0,
          imbalance_level: "severe",
          class_distribution: [
            { label: "no", count: 18, percentage: 90 },
            { label: "yes", count: 2, percentage: 10 },
          ],
        },
        regression: null,
      },
    });

    render(<TargetExplorationPanel datasetId="ds-1" columns={COLUMNS} api={{ fetchEdaTarget }} />);

    await waitFor(() => {
      expect(screen.getByText(/Potential Classification Target Summary/)).toBeInTheDocument();
    });
    expect(screen.getByText(/Majority-to-minority ratio is 9:1/)).toBeInTheDocument();
    expect(
      screen.getByText(/does not guarantee predictive performance/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Quick Guide to Statistical Terms/)).toBeInTheDocument();
  });

  it("renders deterministic insights and filters by category", async () => {
    const fetchEdaInsights = vi.fn().mockResolvedValue({
      result: {
        total_insights: 2,
        counts_by_category: {
          factual_observation: 1,
          heuristic_warning: 1,
          suggested_investigation: 0,
        },
        disclaimer: "Deterministic statistical observations; do not imply causation.",
        insights: [
          {
            id: "dataset_duplicate_rows",
            category: "factual_observation",
            scope: "dataset",
            columns: [],
            title: "Exact duplicate rows detected",
            observation: "The dataset contains 2 exact duplicate rows.",
            measurements: { duplicate_row_count: 2 },
            threshold: null,
            limitation: "May be legitimate repeated events.",
          },
          {
            id: "col_skewed_age",
            category: "heuristic_warning",
            scope: "column",
            columns: ["age"],
            title: "Skewed distribution in 'age'",
            observation: "Right-skewed distribution.",
            measurements: { skewness: 1.8 },
            threshold: { metric: "abs_skewness", value: 1.0 },
            limitation: "Skew is not necessarily an error.",
          },
        ],
      },
    });

    render(<InsightsPanel datasetId="ds-1" columns={COLUMNS} api={{ fetchEdaInsights }} />);

    await waitFor(() => {
      expect(screen.getByText("Exact duplicate rows detected")).toBeInTheDocument();
    });
    expect(screen.getByText("Skewed distribution in 'age'")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Filter by Category"), {
      target: { value: "heuristic_warning" },
    });
    expect(screen.queryByText("Exact duplicate rows detected")).not.toBeInTheDocument();
    expect(screen.getByText("Skewed distribution in 'age'")).toBeInTheDocument();
  });
});
