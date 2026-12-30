import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import OptimizationSetupPage from "./OptimizationSetupPage.jsx";

const MOCK_EXPERIMENTS = {
  items: [
    {
      id: "exp-cls-1",
      name: "Churn Classification",
      problem_type: "binary_classification",
      target_column: "churn",
      status: "ready",
    },
    {
      id: "exp-reg-1",
      name: "House Price Regression",
      problem_type: "regression",
      target_column: "price",
      status: "ready",
    },
  ],
};

const MOCK_METHODS = {
  methods: [
    {
      id: "grid_search",
      display_name: "Grid Search",
      description: "Exhaustive bounded search.",
      available: true,
    },
    {
      id: "random_search",
      display_name: "Random Search",
      description: "Reproducible seeded sampling.",
      available: true,
    },
    {
      id: "optuna_tpe",
      display_name: "Bayesian Optimization (Optuna TPE)",
      description: "Tree-structured Parzen Estimator.",
      available: false,
      dependency_note: "Install optuna to enable Bayesian search.",
    },
  ],
  optuna_status: { available: false, reason: "optuna not installed" },
  profiles: {
    classification: [
      {
        id: "fast",
        label: "Fast",
        description: "Quick exploration.",
        default_method: "random_search",
        default_model_ids: ["logistic_regression"],
        max_trials: 10,
        max_trials_per_model: 10,
        max_grid_combinations: 60,
        max_duration_seconds: 120,
      },
      {
        id: "balanced",
        label: "Balanced",
        description: "Balanced search.",
        default_method: "random_search",
        default_model_ids: ["logistic_regression", "random_forest_classifier"],
        max_trials: 20,
        max_trials_per_model: 12,
        max_grid_combinations: 120,
        max_duration_seconds: 300,
      },
    ],
    regression: [
      {
        id: "balanced",
        label: "Balanced",
        description: "Balanced regression search.",
        default_method: "random_search",
        default_model_ids: ["ridge", "random_forest_regressor"],
        max_trials: 20,
        max_trials_per_model: 12,
        max_grid_combinations: 120,
        max_duration_seconds: 300,
      },
    ],
  },
  hard_limits: {
    max_trials: 500,
    max_trials_per_model: 200,
    max_grid_combinations: 500,
    max_duration_seconds: 7200,
    max_cpu_workers: 8,
  },
};

const MOCK_CLS_CATALOG = {
  models: [
    {
      id: "logistic_regression",
      display_name: "Logistic Regression",
      description: "Linear classifier",
      computational_cost: "low",
      scaling_recommended: true,
      available: true,
      is_baseline: false,
    },
    {
      id: "random_forest_classifier",
      display_name: "Random Forest Classifier",
      description: "Tree ensemble",
      computational_cost: "medium",
      scaling_recommended: false,
      available: true,
      is_baseline: false,
    },
  ],
  baseline_strategies: [{ id: "most_frequent", label: "Most Frequent" }],
  target_transforms: [],
};

const MOCK_REG_CATALOG = {
  models: [
    {
      id: "ridge",
      display_name: "Ridge Regression",
      description: "L2 linear regressor",
      computational_cost: "low",
      scaling_recommended: true,
      available: true,
      is_baseline: false,
    },
    {
      id: "random_forest_regressor",
      display_name: "Random Forest Regressor",
      description: "Tree ensemble regressor",
      computational_cost: "medium",
      scaling_recommended: false,
      available: true,
      is_baseline: false,
    },
  ],
  baseline_strategies: [{ id: "mean", label: "Mean" }],
  target_transforms: [
    { id: "none", label: "None" },
    { id: "log1p", label: "log1p" },
  ],
};

describe("OptimizationSetupPage", () => {
  it("renders methods, disables unavailable Optuna, switches task family, and submits", async () => {
    const submitOptimizationRun = vi.fn().mockResolvedValue({ id: "opt-run-123" });
    const onRunCreated = vi.fn();
    const api = {
      listExperiments: vi.fn().mockResolvedValue(MOCK_EXPERIMENTS),
      fetchOptimizationMethods: vi.fn().mockResolvedValue(MOCK_METHODS),
      fetchClassificationModels: vi.fn().mockResolvedValue(MOCK_CLS_CATALOG),
      fetchRegressionModels: vi.fn().mockResolvedValue(MOCK_REG_CATALOG),
      submitOptimizationRun,
      validateOptimizationImport: vi.fn(),
    };

    render(<OptimizationSetupPage api={api} onRunCreated={onRunCreated} />);

    await waitFor(() => {
      expect(screen.getByText("Logistic Regression")).toBeInTheDocument();
    });

    // Unavailable Optuna radio is disabled and shows dependency note
    const optunaRadio = screen.getByDisplayValue("optuna_tpe");
    expect(optunaRadio).toBeDisabled();
    expect(screen.getByText(/Install optuna/i)).toBeInTheDocument();

    // Switch to regression experiment and confirm target transform & ridge load
    fireEvent.change(screen.getByLabelText("Supervised Experiment"), {
      target: { value: "exp-reg-1" },
    });
    await waitFor(() => {
      expect(screen.getByText("Ridge Regression")).toBeInTheDocument();
    });
    expect(screen.getByLabelText(/Target Transformation/i)).toBeInTheDocument();

    // Switch to Grid Search and submit
    fireEvent.click(screen.getByDisplayValue("grid_search"));
    fireEvent.click(screen.getByRole("button", { name: /Start Hyperparameter Optimization/i }));

    await waitFor(() => {
      expect(submitOptimizationRun).toHaveBeenCalledTimes(1);
    });
    expect(submitOptimizationRun.mock.calls[0][0]).toBe("exp-reg-1");
    expect(submitOptimizationRun.mock.calls[0][1].method).toBe("grid_search");
    expect(onRunCreated).toHaveBeenCalledWith({ id: "opt-run-123" });
  });

  it("validates and applies imported portable JSON configuration", async () => {
    const validateOptimizationImport = vi.fn().mockResolvedValue({
      valid: true,
      normalized_config: {
        name: "Imported Tuning",
        method: "grid_search",
        profile: "custom",
        model_ids: ["logistic_regression"],
        max_trials: 12,
      },
    });
    const api = {
      listExperiments: vi.fn().mockResolvedValue(MOCK_EXPERIMENTS),
      fetchOptimizationMethods: vi.fn().mockResolvedValue(MOCK_METHODS),
      fetchClassificationModels: vi.fn().mockResolvedValue(MOCK_CLS_CATALOG),
      fetchRegressionModels: vi.fn().mockResolvedValue(MOCK_REG_CATALOG),
      submitOptimizationRun: vi.fn(),
      validateOptimizationImport,
    };

    render(<OptimizationSetupPage api={api} />);
    await waitFor(() => {
      expect(screen.getByText("Logistic Regression")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Import JSON Config/i }));
    fireEvent.change(screen.getByLabelText(/Paste exported optimization configuration JSON/i), {
      target: {
        value: JSON.stringify({
          method: "grid_search",
          model_ids: ["logistic_regression"],
          max_trials: 12,
        }),
      },
    });
    fireEvent.click(screen.getByRole("button", { name: /Validate & Apply Config/i }));

    await waitFor(() => {
      expect(validateOptimizationImport).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/validated and applied safely/i)).toBeInTheDocument();
    });
    expect(screen.getByLabelText("Optimization Run Name")).toHaveValue("Imported Tuning");
  });
});
