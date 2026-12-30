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

  it("loads regression model registry and submits regression run with target transform", async () => {
    const api = {
      listExperiments: vi.fn().mockResolvedValue({
        items: [
          {
            id: "exp-reg-1",
            name: "Housing Price Regression",
            problem_type: "regression",
            target_column: "price",
            status: "ready_for_training",
          },
        ],
      }),
      fetchClassificationModels: vi.fn(),
      fetchRegressionModels: vi.fn().mockResolvedValue({
        models: [
          {
            id: "dummy_regressor",
            display_name: "Dummy Regressor",
            is_baseline: true,
            available: true,
            default_hyperparameters: { strategy: "mean" },
            hyperparameters: [],
          },
          {
            id: "ridge_regressor",
            display_name: "Ridge Regression",
            description: "L2 regularized linear regressor",
            is_baseline: false,
            available: true,
            computational_cost: "low",
            scaling_recommended: true,
            supports_sample_weight: true,
            default_hyperparameters: { alpha: 1.0 },
            hyperparameters: [
              { name: "alpha", param_type: "float", default: 1.0, min_value: 0.0001, max_value: 1000 },
            ],
          },
          {
            id: "xgb_regressor",
            display_name: "XGBoost Regressor (Optional)",
            description: "Optional gradient boosting regressor",
            is_baseline: false,
            available: false,
            computational_cost: "medium",
            dependency_note: "Optional dependency 'xgboost' is not installed.",
            default_hyperparameters: {},
            hyperparameters: [],
          },
        ],
        profiles: [
          { id: "fast", label: "Fast", description: "Fast regressors", model_ids: ["ridge_regressor"] },
          {
            id: "balanced",
            label: "Balanced",
            description: "Balanced regressors",
            model_ids: ["ridge_regressor"],
          },
        ],
        baseline_strategies: [
          { id: "mean", label: "Mean Target" },
          { id: "median", label: "Median Target" },
        ],
        baseline_explanation: "DummyRegressor provides a minimum regression floor.",
        target_transforms: [
          { id: "none", label: "None (Original Units)" },
          { id: "log1p", label: "Log1p (ln(1 + y))" },
        ],
      }),
      submitTrainingRun: vi.fn().mockResolvedValue({ id: "run-reg-1" }),
    };
    const onRunCreated = vi.fn();

    render(<ModelSelectionPage api={api} onRunCreated={onRunCreated} />);

    await waitFor(() => {
      expect(screen.getByLabelText(/Target Transformation/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Regression Model Training/i)).toBeInTheDocument();
    expect(api.fetchRegressionModels).toHaveBeenCalledTimes(1);
    expect(api.fetchClassificationModels).not.toHaveBeenCalled();

    // Select log1p target transform
    fireEvent.change(screen.getByLabelText(/Target Transformation/i), {
      target: { value: "log1p" },
    });
    expect(screen.getByText(/Target transform active \(log1p\)/i)).toBeInTheDocument();

    // Switch to Advanced Mode and verify unavailable XGBoost regressor is disabled
    fireEvent.click(screen.getByRole("button", { name: /Advanced Mode/i }));
    expect(screen.getByLabelText(/XGBoost Regressor/i)).toBeDisabled();

    // Submit regression run
    fireEvent.click(screen.getByRole("button", { name: /Start Regression Training/i }));
    await waitFor(() => {
      expect(api.submitTrainingRun).toHaveBeenCalledTimes(1);
    });
    const [submittedExpId, submittedPayload] = api.submitTrainingRun.mock.calls[0];
    expect(submittedExpId).toBe("exp-reg-1");
    expect(submittedPayload.baseline_strategy).toBe("mean");
    expect(submittedPayload.target_transform).toEqual({ method: "log1p" });
    expect(onRunCreated).toHaveBeenCalledWith({ id: "run-reg-1" });
  });
});
