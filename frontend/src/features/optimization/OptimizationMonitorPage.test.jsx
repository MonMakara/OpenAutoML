import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import OptimizationMonitorPage from "./OptimizationMonitorPage.jsx";

const BASE_RUN = {
  id: "opt-run-1",
  experiment_id: "exp-1",
  dataset_id: "ds-1",
  split_id: "sp-1",
  name: "Ridge Grid Search",
  problem_type: "regression",
  profile: "fast",
  method: "grid_search",
  primary_metric: "rmse",
  direction: "minimize",
  status: "running",
  current_stage: "evaluating_trials",
  current_model_id: "ridge",
  current_trial_number: 2,
  current_fold: 2,
  total_folds: 3,
  max_trials: 6,
  completed_trials: 1,
  failed_trials: 0,
  pruned_trials: 0,
  best_trial_id: "t-1",
  best_score: 0.4215,
  resumed_count: 0,
  resume_note: null,
  cancel_requested: false,
  duration_seconds: 1.2,
  warnings: [],
  error_message: null,
  run_config: { method: "grid_search" },
  artifacts: [],
};

describe("OptimizationMonitorPage", () => {
  it("polls live status, stops upon completion, and loads results", async () => {
    const fetchOptimizationStatus = vi.fn().mockResolvedValue({
      ...BASE_RUN,
      status: "completed",
      current_stage: "completed",
      completed_trials: 6,
      remaining_trial_budget: 0,
      best_score: 0.3125,
      elapsed_seconds: 2.5,
    });
    const fetchOptimizationResults = vi.fn().mockResolvedValue({
      id: "opt-run-1",
      status: "completed",
      best_score: 0.3125,
      trials: [{ id: "t-1" }, { id: "t-2" }],
      ranking: {},
      artifacts: [],
    });
    const api = {
      fetchOptimizationRun: vi.fn().mockResolvedValue(BASE_RUN),
      fetchOptimizationStatus,
      fetchOptimizationResults,
      cancelOptimizationRun: vi.fn(),
      resumeOptimizationRun: vi.fn(),
      refitOptimizationTrial: vi.fn(),
    };

    render(<OptimizationMonitorPage runId="opt-run-1" api={api} pollIntervalMs={20} />);

    await waitFor(() => {
      expect(screen.getByText("Ridge Grid Search")).toBeInTheDocument();
    });
    await waitFor(() => {
      expect(fetchOptimizationResults).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/Optimization Results & Governance/i)).toBeInTheDocument();
    });
    expect(screen.getAllByText("0.3125").length).toBeGreaterThanOrEqual(1);
  });

  it("supports requesting cancellation on active runs and resuming interrupted runs", async () => {
    const cancelOptimizationRun = vi.fn().mockResolvedValue({
      id: "opt-run-1",
      status: "cancelling",
      cancel_requested: true,
      message: "Cancellation requested.",
    });
    const resumeOptimizationRun = vi.fn().mockResolvedValue({
      id: "opt-run-2",
      status: "queued",
      resumed_count: 1,
      resume_note: "Continuation run #1.",
      message: "Resumed.",
    });

    const activeApi = {
      fetchOptimizationRun: vi.fn().mockResolvedValue(BASE_RUN),
      fetchOptimizationStatus: vi.fn().mockResolvedValue({
        ...BASE_RUN,
        remaining_trial_budget: 5,
        elapsed_seconds: 1.5,
      }),
      fetchOptimizationResults: vi.fn(),
      cancelOptimizationRun,
      resumeOptimizationRun,
      refitOptimizationTrial: vi.fn(),
    };

    const { unmount } = render(
      <OptimizationMonitorPage runId="opt-run-1" api={activeApi} pollIntervalMs={5000} />
    );
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Cancel Optimization/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /Cancel Optimization/i }));
    await waitFor(() => {
      expect(cancelOptimizationRun).toHaveBeenCalledWith("opt-run-1");
    });
    unmount();

    const interruptedRun = {
      ...BASE_RUN,
      id: "opt-run-2",
      status: "interrupted",
      completed_trials: 2,
      max_trials: 6,
    };
    const interruptedApi = {
      fetchOptimizationRun: vi.fn().mockResolvedValue(interruptedRun),
      fetchOptimizationStatus: vi.fn().mockResolvedValue({
        ...interruptedRun,
        status: "running",
        remaining_trial_budget: 4,
      }),
      fetchOptimizationResults: vi.fn().mockResolvedValue({
        id: "opt-run-2",
        status: "interrupted",
        best_score: 0.4215,
        trials: [],
        ranking: {},
        artifacts: [],
      }),
      cancelOptimizationRun,
      resumeOptimizationRun,
      refitOptimizationTrial: vi.fn(),
    };

    render(
      <OptimizationMonitorPage runId="opt-run-2" api={interruptedApi} pollIntervalMs={5000} />
    );
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Resume Remaining Trials/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /Resume Remaining Trials/i }));
    await waitFor(() => {
      expect(resumeOptimizationRun).toHaveBeenCalledWith("opt-run-2");
    });
  });
});
