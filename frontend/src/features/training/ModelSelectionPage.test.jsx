import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ModelSelectionPage from "./ModelSelectionPage.jsx";

describe("ModelSelectionPage", () => {
  it("loads backend model registry once, renders unavailable optional models, and submits a run", async () => {
    const api = {
      listExperiments: vi.fn().mockResolvedValue({
        items: [
          {
            id: "exp-1",
            name: "Churn Classifier",
            problem_type: "binary_classification",
            target_column: "churn",
            status: "ready_for_training",
          },
        ],
      }),
      fetchClassificationModels: vi.fn().mockResolvedValue({
        models: [
          {
            id: "dummy_classifier",
            display_name: "Dummy Classifier",
            is_baseline: true,
            available: true,
            default_hyperparameters: { strategy: "most_frequent" },
            hyperparameters: [],
          },
          {
            id: "logistic_regression",
            display_name: "Logistic Regression",
            description: "Linear classifier",
            is_baseline: false,
            available: true,
            computational_cost: "low",
            scaling_recommended: true,
            supports_class_weight: true,
            default_hyperparameters: { C: 1.0 },
            hyperparameters: [
              { name: "C", param_type: "float", default: 1.0, min_value: 0.001, max_value: 100 },
            ],
          },
          {
            id: "xgb_classifier",
            display_name: "XGBoost Classifier (Optional)",
            description: "Optional booster",
            is_baseline: false,
            available: false,
            computational_cost: "medium",
            dependency_note: "Optional dependency 'xgboost' is not installed.",
            default_hyperparameters: {},
            hyperparameters: [],
          },
        ],
        profiles: [
          { id: "fast", label: "Fast", description: "Fast set", model_ids: ["logistic_regression"] },
          {
            id: "balanced",
            label: "Balanced",
            description: "Balanced set",
            model_ids: ["logistic_regression"],
          },
        ],
        baseline_strategies: [{ id: "most_frequent", label: "Most Frequent Class" }],
        baseline_explanation: "Baselines establish the minimum floor.",
      }),
      submitTrainingRun: vi.fn().mockResolvedValue({ id: "run-99" }),
    };
    const onRunCreated = vi.fn();

    render(<ModelSelectionPage api={api} onRunCreated={onRunCreated} />);

    await waitFor(() => {
      expect(screen.getByText(/Select Training Profile/i)).toBeInTheDocument();
    });
    expect(api.fetchClassificationModels).toHaveBeenCalledTimes(1);

    // Switch to Advanced Mode and verify unavailable XGBoost is disabled and explained.
    fireEvent.click(screen.getByRole("button", { name: /Advanced Mode/i }));
    expect(screen.getByText(/Optional dependency 'xgboost' is not installed/i)).toBeInTheDocument();
    const xgbCheckbox = screen.getByLabelText(/XGBoost Classifier/i);
    expect(xgbCheckbox).toBeDisabled();

    // Submit training run
    fireEvent.click(screen.getByRole("button", { name: /Start Classification Training/i }));
    await waitFor(() => {
      expect(api.submitTrainingRun).toHaveBeenCalledTimes(1);
    });
    expect(onRunCreated).toHaveBeenCalledWith({ id: "run-99" });
  });
});
