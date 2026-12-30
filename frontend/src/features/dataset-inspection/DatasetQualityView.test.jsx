import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import DatasetQualityView from "./DatasetQualityView.jsx";
import DatasetStatisticsView from "./DatasetStatisticsView.jsx";

const ANALYSIS_FIXTURE = {
  row_count: 10,
  column_count: 3,
  duplicate_row_count: 2,
  duplicate_row_percentage: 20.0,
  total_missing_values: 3,
  total_missing_percentage: 10.0,
  column_type_counts: {
    numerical: 1,
    categorical: 1,
    boolean: 1,
    datetime: 0,
    text: 0,
    unknown: 0,
  },
  quality_indicators: {
    columns_with_missing: ["price"],
    all_missing_columns: [],
    constant_columns: ["region"],
    high_cardinality_columns: [],
    mixed_type_columns: [],
    non_finite_columns: ["price"],
  },
  columns: [
    {
      name: "price",
      dtype: "float64",
      inferred_type: "numerical",
      detected_type: "numerical",
      missing_count: 3,
      non_null_count: 7,
      missing_percentage: 30.0,
      unique_count: 6,
      unique_percentage: 85.71,
      finite_count: 6,
      non_finite_count: 1,
      min: 10.0,
      q1: 20.0,
      median: 35.0,
      mean: 40.0,
      q3: 55.0,
      max: 90.0,
      std: 25.5,
    },
    {
      name: "region",
      dtype: "str",
      inferred_type: "categorical",
      detected_type: "categorical",
      missing_count: 0,
      non_null_count: 10,
      missing_percentage: 0.0,
      unique_count: 1,
      unique_percentage: 10.0,
    },
    {
      name: "active",
      dtype: "bool",
      inferred_type: "categorical",
      detected_type: "boolean",
      missing_count: 0,
      non_null_count: 10,
      missing_percentage: 0.0,
      unique_count: 2,
      unique_percentage: 20.0,
    },
  ],
};

describe("DatasetQualityView & DatasetStatisticsView", () => {
  it("visualizes missingness, type distribution, duplicates, and neutral observations", () => {
    render(<DatasetQualityView analysis={ANALYSIS_FIXTURE} />);

    expect(screen.getByText(/not automatically errors/i)).toBeInTheDocument();
    expect(screen.getByText("20%")).toBeInTheDocument();
    expect(screen.getByText("30%")).toBeInTheDocument();
    expect(
      screen.getByRole("progressbar", { name: "Missing percentage for price" })
    ).toHaveAttribute("aria-valuenow", "30");
    expect(screen.getByText(/Constant columns/i)).toHaveTextContent("region");
    expect(screen.getByText(/non-finite values/i)).toHaveTextContent("price");
  });

  it("renders numerical summary statistics and handles datasets with no numerical columns", () => {
    const { rerender } = render(<DatasetStatisticsView analysis={ANALYSIS_FIXTURE} />);

    expect(screen.getByText("price")).toBeInTheDocument();
    expect(screen.getByText("25.5")).toBeInTheDocument();
    expect(screen.getByText("90")).toBeInTheDocument();

    rerender(
      <DatasetStatisticsView
        analysis={{
          ...ANALYSIS_FIXTURE,
          columns: ANALYSIS_FIXTURE.columns.filter((c) => c.detected_type !== "numerical"),
        }}
      />
    );
    expect(screen.getByText(/No numerical columns were detected/i)).toBeInTheDocument();
  });
});
