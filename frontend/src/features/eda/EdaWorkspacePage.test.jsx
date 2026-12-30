import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import EdaWorkspacePage from "./EdaWorkspacePage.jsx";

const SAMPLE_OVERVIEW = {
  dataset_id: "11111111-1111-4111-8111-111111111111",
  display_name: "Housing Sample",
  file_format: "csv",
  file_size_bytes: 2048,
  analyzed_at: "2026-01-01T00:00:00Z",
  row_count: 100,
  column_count: 2,
  duplicate_row_count: 2,
  duplicate_row_percentage: 2.0,
  total_missing_cells: 5,
  total_missing_percentage: 2.5,
  type_counts: { numerical: 1, categorical: 1 },
  columns: [
    {
      name: "price",
      dtype: "float64",
      detected_type: "numerical",
      has_mixed_types: false,
      missing_count: 2,
      missing_percentage: 2.0,
      unique_count: 85,
      is_constant: false,
    },
    {
      name: "<script>alert(1)</script>",
      dtype: "str",
      detected_type: "categorical",
      has_mixed_types: false,
      missing_count: 3,
      missing_percentage: 3.0,
      unique_count: 4,
      is_constant: false,
    },
  ],
  descriptive_statistics: [
    {
      column: "price",
      dtype: "float64",
      detected_type: "numerical",
      has_mixed_types: false,
      statistics: {
        valid_count: 98,
        missing_count: 2,
        mean: 250000.5,
        median: 240000.0,
        std: 45000.0,
        min: 120000.0,
        q1: 210000.0,
        q3: 290000.0,
        max: 450000.0,
        iqr: 80000.0,
        skewness: 0.42,
        excess_kurtosis: -0.15,
      },
    },
    {
      column: "<script>alert(1)</script>",
      dtype: "str",
      detected_type: "categorical",
      has_mixed_types: false,
      statistics: {
        valid_count: 97,
        missing_count: 3,
        unique_count: 4,
        most_frequent_value: "Austin",
        most_frequent_percentage: 40.2,
      },
    },
  ],
  limits: { max_histogram_bins: 100 },
  methodology_notes: ["All counts are exact."],
};

describe("EdaWorkspacePage", () => {
  it("loads overview once, renders 8 tabs, and escapes untrusted column names", async () => {
    const fetchEdaOverview = vi.fn().mockResolvedValue(SAMPLE_OVERVIEW);
    const { container } = render(
      <EdaWorkspacePage datasetId={SAMPLE_OVERVIEW.dataset_id} api={{ fetchEdaOverview }} />
    );

    await waitFor(() => {
      expect(screen.getByText(/Housing Sample — EDA Workspace/)).toBeInTheDocument();
    });

    // Single fetch regression check (no infinite loop).
    expect(fetchEdaOverview).toHaveBeenCalledTimes(1);

    // All 8 tabs present.
    expect(screen.getAllByRole("tab")).toHaveLength(8);
    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");

    // Untrusted HTML/script column name rendered strictly as text.
    expect(screen.getByText("<script>alert(1)</script>")).toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();

    // Switching tabs updates aria-selected.
    fireEvent.click(screen.getByRole("tab", { name: "Correlation" }));
    expect(screen.getByRole("tab", { name: "Correlation" })).toHaveAttribute(
      "aria-selected",
      "true"
    );
  });

  it("displays an actionable error state and retries on demand", async () => {
    const fetchEdaOverview = vi
      .fn()
      .mockRejectedValueOnce(new Error("Dataset temporarily unavailable"))
      .mockResolvedValueOnce(SAMPLE_OVERVIEW);

    render(
      <EdaWorkspacePage datasetId={SAMPLE_OVERVIEW.dataset_id} api={{ fetchEdaOverview }} />
    );

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Dataset temporarily unavailable");
    });

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => {
      expect(screen.getByText(/Housing Sample — EDA Workspace/)).toBeInTheDocument();
    });
    expect(fetchEdaOverview).toHaveBeenCalledTimes(2);
  });
});
