import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import PreprocessingComparisonPanel from "./PreprocessingComparisonPanel.jsx";

describe("PreprocessingComparisonPanel", () => {
  it("renders before-and-after metrics, exploratory notice, distribution changes, and escapes XSS", () => {
    const previewResult = {
      exploratory_preview_only: true,
      exploratory_notice: "Exploratory preview only; parameters are not reused for training.",
      sampling: { sampled: false },
      original_summary: { row_count: 10, column_count: 3, missing_cells: 2, duplicate_rows: 1 },
      processed_summary: { row_count: 9, column_count: 4, missing_cells: 0, duplicate_rows: 0 },
      generated_features: ["city__Austin", "city__Denver"],
      excluded_features: ["city"],
      warnings: ["Column 'const' is constant."],
      numerical_distribution_changes: [
        {
          column: "age",
          before: { mean: 35, median: 34, std: 8.2, skewness: 0.4 },
          after: { mean: 0, median: -0.1, std: 1.0, skewness: 0.4 },
        },
      ],
      original_sample: {
        columns: ["age", "city"],
        rows: [{ age: 25, city: "<script>alert(1)</script>" }],
      },
      processed_sample: {
        columns: ["age", "city__Austin"],
        rows: [{ age: -1.2, city__Austin: 1 }],
      },
    };

    const { container } = render(<PreprocessingComparisonPanel previewResult={previewResult} />);

    expect(screen.getByText(/Exploratory Preview Only:/)).toBeInTheDocument();
    expect(screen.getByText("10 → 9")).toBeInTheDocument();
    expect(screen.getByText("2 → 0")).toBeInTheDocument();
    expect(screen.getByText(/no longer in their original physical units/i)).toBeInTheDocument();
    expect(screen.getByText("<script>alert(1)</script>")).toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();
  });
});
