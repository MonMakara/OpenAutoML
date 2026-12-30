import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import OptimizationHistoryPage from "./OptimizationHistoryPage.jsx";

const MOCK_RUNS = {
  items: [
    {
      id: "opt-1",
      experiment_id: "exp-1",
      experiment_name: "Churn Exp",
      split_id: "sp-1",
      name: "Churn Random Search",
      problem_type: "binary_classification",
      method: "random_search",
      primary_metric: "f1",
      direction: "maximize",
      status: "completed",
      max_trials: 10,
      completed_trials: 10,
      failed_trials: 0,
      pruned_trials: 0,
      best_score: 0.875,
      duration_seconds: 3.4,
    },
    {
      id: "opt-2",
      experiment_id: "exp-2",
      experiment_name: "Price Exp",
      split_id: "sp-2",
      name: "Price Grid Search",
      problem_type: "regression",
      method: "grid_search",
      primary_metric: "rmse",
      direction: "minimize",
      status: "completed",
      max_trials: 8,
      completed_trials: 8,
      failed_trials: 0,
      pruned_trials: 0,
      best_score: 0.31,
      duration_seconds: 2.1,
    },
  ],
  pagination: { total: 2, limit: 15, offset: 0, has_more: false },
};

describe("OptimizationHistoryPage", () => {
  it("lists mixed optimization runs with comparability warnings and supports method filtering", async () => {
    const listOptimizationRuns = vi.fn().mockResolvedValue(MOCK_RUNS);
    const fetchOptimizationRun = vi.fn().mockResolvedValue({
      id: "opt-1",
      experiment_id: "exp-1",
      run_config: { method: "random_search", model_ids: ["logistic_regression"] },
    });

    render(<OptimizationHistoryPage api={{ listOptimizationRuns, fetchOptimizationRun }} />);

    await waitFor(() => {
      expect(screen.getByText("Churn Random Search")).toBeInTheDocument();
      expect(screen.getByText("Price Grid Search")).toBeInTheDocument();
    });

    // Mixed task & split warnings shown
    expect(screen.getByText(/Mixed Task Families/i)).toBeInTheDocument();
    expect(screen.getByText(/Different Dataset Splits/i)).toBeInTheDocument();

    // Filter by method
    fireEvent.change(screen.getByLabelText("Search Method"), { target: { value: "grid_search" } });
    await waitFor(() => {
      expect(listOptimizationRuns).toHaveBeenLastCalledWith(
        expect.objectContaining({ method: "grid_search" })
      );
    });
  });
});
