import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ExplainabilityWorkspacePage from "./ExplainabilityWorkspacePage.jsx";

describe("ExplainabilityWorkspacePage", () => {
  it("loads method catalog, disables unavailable optional methods, and runs explanations", async () => {
    const mockApi = {
      listExplainabilityMethods: vi.fn().mockResolvedValue({
        methods: [
          {
            id: "permutation_importance",
            display_name: "Permutation Feature Importance",
            description: "Model-agnostic permutation importance",
            available: true,
          },
          {
            id: "shap",
            display_name: "SHAP",
            description: "Optional SHAP",
            available: false,
            dependency_note: "Optional dependency 'shap' is not installed.",
          },
        ],
        non_causal_disclaimer: "Does not establish causality.",
      }),
      createExplainabilityRun: vi.fn().mockResolvedValue({
        run_id: "xai-1",
        evaluation_id: "eval-9",
        model_display_name: "Logistic Regression",
        problem_type: "binary_classification",
        available_sections: ["permutation_importance"],
        data_selection: { background: { sample_size: 40, partition: "train" } },
        feature_lineage: [{ original_feature: "f1", transformed_features: ["num__f1"] }],
        insights: [
          {
            method: "permutation_importance",
            summary: "Shuffling f1 changed f1 by 0.25.",
            output_space: "metric_delta:f1",
            limitation: "Correlated features may share importance.",
          },
        ],
      }),
      getExplainabilityReportUrl: vi.fn((id, fmt) => `/api/explainability/runs/${id}/export?format=${fmt}`),
      getCombinedReportUrl: vi.fn((id, fmt) => `/api/explainability/runs/${id}/combined-report?format=${fmt}`),
      getExplainabilityImportance: vi.fn().mockResolvedValue({
        results: {
          permutation_importance: {
            method: "permutation_importance",
            metric: "f1",
            importances: [{ feature: "f1", importance_mean: 0.25, importance_std: 0.02, rank: 1 }],
          },
        },
      }),
    };

    render(<ExplainabilityWorkspacePage initialArtifactId="art-123" api={mockApi} />);

    await waitFor(() => {
      expect(screen.getByText("Permutation Feature Importance")).toBeInTheDocument();
    });
    expect(screen.getByText("Optional dependency 'shap' is not installed.")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Run Explanations" }));

    await waitFor(() => {
      expect(mockApi.createExplainabilityRun).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText(/Shuffling f1 changed f1 by 0.25/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Dashboard" })).toHaveAttribute("href", "#/");

    fireEvent.click(screen.getByRole("button", { name: "Explanation Reports" }));
    expect(screen.getByRole("link", { name: "Combined JSON" })).toHaveAttribute(
      "href",
      "/api/explainability/runs/xai-1/combined-report?format=json"
    );
  });
});
