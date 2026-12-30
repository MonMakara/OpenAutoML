import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import DatasetDetailPage from "./DatasetDetailPage.jsx";

const SAMPLE_ANALYSIS = {
  dataset_id: "11111111-1111-4111-8111-111111111111",
  display_name: "Retail Orders",
  file_format: "csv",
  file_size_bytes: 4096,
  row_count: 100,
  column_count: 3,
  total_cells: 300,
  duplicate_row_count: 4,
  duplicate_row_percentage: 4.0,
  total_missing_values: 6,
  total_missing_percentage: 2.0,
  numerical_columns: ["revenue"],
  categorical_columns: ["city", "const_col"],
  boolean_columns: [],
  datetime_columns: [],
  text_columns: [],
  unknown_columns: [],
  column_type_counts: {
    numerical: 1,
    categorical: 2,
    boolean: 0,
    datetime: 0,
    text: 0,
    unknown: 0,
  },
  quality_indicators: {
    columns_with_missing: ["revenue"],
    all_missing_columns: [],
    constant_columns: ["const_col"],
    high_cardinality_columns: [],
    mixed_type_columns: [],
    non_finite_columns: [],
  },
  methodology_notes: ["All counts are exact."],
  columns: [
    {
      name: "revenue",
      dtype: "float64",
      inferred_type: "numerical",
      detected_type: "numerical",
      missing_count: 6,
      non_null_count: 94,
      missing_percentage: 6.0,
      unique_count: 80,
      unique_percentage: 85.11,
      is_constant: false,
      is_all_missing: false,
      is_high_cardinality: false,
      has_mixed_types: false,
      finite_count: 94,
      non_finite_count: 0,
      min: 10.0,
      max: 500.0,
      mean: 120.5,
      median: 110.0,
      std: 45.2,
      q1: 60.0,
      q3: 180.0,
    },
    {
      name: "const_col",
      dtype: "str",
      inferred_type: "categorical",
      detected_type: "categorical",
      missing_count: 0,
      non_null_count: 100,
      missing_percentage: 0.0,
      unique_count: 1,
      unique_percentage: 1.0,
      is_constant: true,
      is_all_missing: false,
      is_high_cardinality: false,
      has_mixed_types: false,
      finite_count: null,
      non_finite_count: 0,
    },
  ],
};

describe("DatasetDetailPage", () => {
  it("renders summary KPIs, switches tabs, and handles error + retry", async () => {
    const fetchDatasetAnalysis = vi
      .fn()
      .mockRejectedValueOnce(new Error("Dataset not found."))
      .mockResolvedValueOnce(SAMPLE_ANALYSIS);

    render(
      <DatasetDetailPage
        datasetId={SAMPLE_ANALYSIS.dataset_id}
        api={{ fetchDatasetAnalysis }}
      />
    );

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Dataset not found/i);
    });

    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Retail Orders" })).toBeInTheDocument();
    });

    expect(screen.getByText("100")).toBeInTheDocument();
    expect(screen.getByText("4.0 KB")).toBeInTheDocument();
    expect(screen.getByText("6")).toBeInTheDocument();
    expect(screen.getByText("4")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Columns" }));
    expect(screen.getByText("revenue")).toBeInTheDocument();
    expect(screen.getByText("Constant")).toBeInTheDocument();
    expect(fetchDatasetAnalysis).toHaveBeenCalledTimes(2);
  });

  it("fetches analysis only once when using the default api prop", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      json: async () => SAMPLE_ANALYSIS,
    });

    try {
      render(<DatasetDetailPage datasetId={SAMPLE_ANALYSIS.dataset_id} />);
      await waitFor(() => {
        expect(screen.getByRole("heading", { name: "Retail Orders" })).toBeInTheDocument();
      });
      await new Promise((resolve) => setTimeout(resolve, 25));
      expect(fetchSpy).toHaveBeenCalledTimes(1);
    } finally {
      fetchSpy.mockRestore();
    }
  });
});
