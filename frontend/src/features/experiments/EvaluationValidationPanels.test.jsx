import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import CrossValidationStepPanel from "./CrossValidationStepPanel.jsx";
import MetricsImbalanceStepPanel from "./MetricsImbalanceStepPanel.jsx";
import ResourcesStepPanel from "./ResourcesStepPanel.jsx";

describe("Evaluation & Validation Step Panels", () => {
  it("disables stratified CV options for regression and updates fold count", () => {
    let cfg = {
      problem_type: "regression",
      cross_validation: {
        enabled: true,
        strategy: "kfold",
        n_splits: 5,
        n_repeats: 1,
        shuffle: true,
        random_state: 42,
        gap: 0,
      },
    };
    const updateConfig = vi.fn((fn) => {
      cfg = fn(cfg);
    });

    render(<CrossValidationStepPanel config={cfg} updateConfig={updateConfig} />);

    const stratifiedOpt = screen.getByRole("option", { name: /^Stratified K-Fold/i });
    expect(stratifiedOpt).toBeDisabled();
    expect(screen.getByRole("option", { name: /^Repeated Stratified K-Fold/i })).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/Number of Folds/i), { target: { value: "8" } });
    expect(cfg.cross_validation.n_splits).toBe(8);
  });

  it("filters metrics by task type and disables imbalance options for regression", () => {
    let cfg = {
      problem_type: "regression",
      metrics: {
        primary_metric: "rmse",
        additional_metrics: ["mae"],
        averaging: null,
        positive_label: null,
      },
      imbalance: { strategy: "none", sampling_strategy: "auto", k_neighbors: 5 },
    };
    const updateConfig = vi.fn((fn) => {
      cfg = fn(cfg);
    });

    render(<MetricsImbalanceStepPanel config={cfg} updateConfig={updateConfig} />);

    expect(screen.getByLabelText(/Primary Evaluation Metric/i)).toHaveValue("rmse");
    expect(screen.queryByRole("option", { name: /F1-Score/i })).not.toBeInTheDocument();
    expect(
      screen.getByText(/Class imbalance strategies apply only to classification tasks/i)
    ).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Primary Evaluation Metric/i), {
      target: { value: "mae" },
    });
    expect(cfg.metrics.primary_metric).toBe("mae");
    expect(cfg.metrics.additional_metrics).not.toContain("mae");
  });

  it("updates resource profile presets and displays honest soft-budget disclaimer", () => {
    let cfg = {
      resources: {
        profile: "balanced",
        max_training_duration_seconds: 300,
        max_cpu_workers: 2,
        memory_budget_mb: 2048,
        max_candidate_models: 5,
        deterministic_mode: true,
      },
    };
    const updateConfig = vi.fn((fn) => {
      cfg = fn(cfg);
    });

    render(<ResourcesStepPanel config={cfg} updateConfig={updateConfig} uiMode="beginner" />);

    expect(screen.getByText(/local execution guidelines/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Resource Profile/i), {
      target: { value: "thorough" },
    });
    expect(cfg.resources.profile).toBe("thorough");
    expect(cfg.resources.max_training_duration_seconds).toBe(900);
    expect(cfg.resources.max_candidate_models).toBe(10);
  });
});
