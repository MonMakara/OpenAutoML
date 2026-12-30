import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ExperimentWizardPage from "./ExperimentWizardPage.jsx";

describe("ExperimentWizardPage", () => {
  it("loads catalogs once, navigates wizard steps, toggles beginner/advanced mode, and saves draft", async () => {
    const api = {
      fetchDatasets: vi.fn().mockResolvedValue({
        items: [{ id: "ds-1", display_name: "Churn", row_count: 40, column_count: 2 }],
      }),
      fetchDatasetAnalysis: vi.fn().mockResolvedValue({
        columns: [
          { name: "age", detected_type: "numerical", missing_count: 0 },
          { name: "churn", detected_type: "categorical", missing_count: 0 },
        ],
      }),
      listPreprocessingConfigurations: vi.fn().mockResolvedValue({ items: [] }),
      fetchProblemTypes: vi.fn().mockResolvedValue({
        supported: [
          { id: "binary_classification", label: "Binary Classification" },
          { id: "regression", label: "Regression" },
        ],
        unsupported: [],
      }),
      fetchMetricsCatalog: vi.fn().mockResolvedValue({ metrics: [] }),
      fetchSplittingStrategies: vi.fn().mockResolvedValue({ strategies: [] }),
      fetchCvStrategies: vi.fn().mockResolvedValue({ strategies: [], note: "" }),
      fetchImbalanceStrategies: vi.fn().mockResolvedValue({ strategies: [], integration_rules: [] }),
      fetchResourceProfiles: vi.fn().mockResolvedValue({ profiles: [], disclaimer: "" }),
      fetchProblemRecommendation: vi.fn().mockResolvedValue({
        recommended_problem_type: "binary_classification",
        supporting_evidence: ["2 distinct classes."],
        warnings: [],
      }),
      createExperiment: vi.fn().mockResolvedValue({
        id: "exp-12345678",
        config: { name: "New ML Experiment", target_column: "churn", problem_type: "binary_classification", selected_features: [], excluded_features: [] },
      }),
      fetchExperiment: vi.fn(),
      updateExperiment: vi.fn(),
      validateExperiment: vi.fn(),
      generateExperimentSplit: vi.fn(),
      fetchExperimentSplit: vi.fn(),
      createExperimentSnapshot: vi.fn(),
      listExperimentSnapshots: vi.fn(),
    };

    render(<ExperimentWizardPage initialDatasetId="ds-1" api={api} />);

    await waitFor(() => {
      expect(screen.getByText(/Step 1: Select Dataset/)).toBeInTheDocument();
    });
    expect(api.fetchDatasets).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Advanced Mode" }));
    fireEvent.click(screen.getByRole("button", { name: "Next →" }));
    await waitFor(() => {
      expect(screen.getByText(/Step 2: Choose Target Column/)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Save Draft" }));
    await waitFor(() => {
      expect(api.createExperiment).toHaveBeenCalledTimes(1);
    });
  });
});
