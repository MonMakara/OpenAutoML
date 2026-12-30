import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import PreprocessingWorkspacePage from "./PreprocessingWorkspacePage.jsx";

const SAMPLE_OPTIONS = {
  dataset_id: "11111111-1111-4111-8111-111111111111",
  display_name: "Customer Churn",
  dataset_checksum: "a".repeat(64),
  row_count: 20,
  column_count: 2,
  columns: [
    { name: "age", detected_type: "numerical" },
    { name: "city", detected_type: "categorical" },
  ],
  stage_order: { missing_values: 30, encoding: 70, scaling: 80 },
  operations: [
    {
      operation: "impute_median",
      category: "missing_values",
      stage: 30,
      label: "Median Imputation",
      description: "Fill numeric missing values with median.",
      requires_columns: true,
    },
    {
      operation: "standard_scale",
      category: "scaling",
      stage: 80,
      label: "StandardScaler",
      description: "Standardize features.",
      requires_columns: true,
    },
  ],
  limits: { max_steps: 30 },
  guidance: {},
};

const SAMPLE_RECS = {
  total_recommendations: 1,
  counts_by_classification: { safe_recommendation: 1 },
  disclaimer: "Recommendations do not guarantee higher accuracy.",
  recommendations: [
    {
      id: "rec_impute",
      classification: "safe_recommendation",
      columns: ["age"],
      condition: "1 numerical column has missing values.",
      reason: "Median is robust to skewness.",
      potential_disadvantages: "Reduces variance slightly.",
      suggested_step: {
        id: "rec_step_1",
        category: "missing_values",
        operation: "impute_median",
        columns: ["age"],
        params: {},
        enabled: true,
        name: "Median imputation",
      },
      auto_enabled: true,
    },
  ],
  suggested_config: {
    schema_version: "1.0",
    name: "Recommended Starter",
    description: "",
    selected_features: [],
    excluded_features: [],
    target_column: null,
    steps: [
      {
        id: "rec_step_1",
        category: "missing_values",
        operation: "impute_median",
        columns: ["age"],
        params: {},
        enabled: true,
        name: "Median imputation",
      },
    ],
  },
};

describe("PreprocessingWorkspacePage", () => {
  it("loads once, displays automatic recommendations, validates, and saves config", async () => {
    const api = {
      fetchPreprocessingOptions: vi.fn().mockResolvedValue(SAMPLE_OPTIONS),
      fetchPreprocessingRecommendations: vi.fn().mockResolvedValue(SAMPLE_RECS),
      listPreprocessingConfigurations: vi.fn().mockResolvedValue({ items: [], pagination: { total: 0 } }),
      validatePreprocessingConfigApi: vi
        .fn()
        .mockResolvedValue({ valid: true, errors: [], warnings: [], effective_features: ["age", "city"] }),
      previewPreprocessingConfigApi: vi.fn(),
      createPreprocessingConfiguration: vi.fn().mockResolvedValue({
        id: "cfg-1",
        name: "Recommended Starter",
        version: 1,
        config: SAMPLE_RECS.suggested_config,
      }),
      updatePreprocessingConfiguration: vi.fn(),
      duplicatePreprocessingConfiguration: vi.fn(),
      deletePreprocessingConfiguration: vi.fn(),
    };

    render(<PreprocessingWorkspacePage datasetId={SAMPLE_OPTIONS.dataset_id} api={api} />);

    await waitFor(() => {
      expect(screen.getByText(/Customer Churn — Preprocessing/)).toBeInTheDocument();
    });

    // Verify single initial load (no infinite fetch loop).
    expect(api.fetchPreprocessingOptions).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/1 numerical column has missing values/)).toBeInTheDocument();

    // Validate
    fireEvent.click(screen.getByRole("button", { name: "Validate" }));
    await waitFor(() => {
      expect(screen.getByText(/Valid configuration/)).toBeInTheDocument();
    });

    // Save
    fireEvent.click(screen.getByRole("button", { name: "Save Configuration" }));
    await waitFor(() => {
      expect(api.createPreprocessingConfiguration).toHaveBeenCalledTimes(1);
    });
  });
});
