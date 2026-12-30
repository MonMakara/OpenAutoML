import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ExperimentReviewPanel from "./ExperimentReviewPanel.jsx";

const BASE_CONFIG = {
  name: "Churn Classifier",
  target_column: "churn",
  problem_type: "binary_classification",
  missing_target_policy: "error",
  preprocessing_config_id: "prep_1",
  split: {
    mode: "train_test",
    strategy: "stratified",
    train_size: 0.8,
    validation_size: 0.0,
    test_size: 0.2,
  },
  cross_validation: {
    enabled: true,
    strategy: "stratified_kfold",
    n_splits: 5,
    n_repeats: 1,
  },
  metrics: {
    primary_metric: "f1",
    additional_metrics: ["roc_auc"],
  },
  imbalance: { strategy: "class_weight" },
  resources: {
    profile: "balanced",
    max_training_duration_seconds: 300,
    max_cpu_workers: 2,
    memory_budget_mb: 2048,
    max_candidate_models: 5,
  },
};

describe("ExperimentReviewPanel", () => {
  it("shows honest training-readiness banner, snapshots, and direct section edit navigation", () => {
    const onJumpToStep = vi.fn();
    const onValidate = vi.fn();
    const onCreateSnapshot = vi.fn();

    render(
      <ExperimentReviewPanel
        config={BASE_CONFIG}
        datasetId="ds_1"
        datasets={[{ id: "ds_1", display_name: "churn.csv" }]}
        prepConfigs={[{ id: "prep_1", name: "Standard Prep", version: 2 }]}
        effectiveSelected={["age", "tenure", "spend"]}
        validationResult={{
          ready_for_training: true,
          errors: [],
          warnings: [{ section: "imbalance", code: "W1", message: "Moderate class imbalance." }],
          info: ["Target has 2 classes."],
          readiness_note: "Experiment ready for model training. Actual model training will execute in Milestone 6.",
        }}
        snapshots={[
          {
            id: "snap_01",
            experiment_version: 2,
            split_id: "spl_01",
            snapshot_sha256: "1234567890abcdef1234567890abcdef",
            created_at: "2026-12-30T10:00:00Z",
          },
        ]}
        onJumpToStep={onJumpToStep}
        onValidate={onValidate}
        onSaveDraft={vi.fn()}
        onCreateSnapshot={onCreateSnapshot}
      />
    );

    expect(screen.getByText("Experiment ready for model training.")).toBeInTheDocument();
    expect(screen.getByText(/Milestone 6/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Start Training/i })).not.toBeInTheDocument();
    expect(screen.getByText(/snap_01/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Edit Data Splitting/i }));
    expect(onJumpToStep).toHaveBeenCalledWith(5);

    fireEvent.click(screen.getByRole("button", { name: /Create Immutable Snapshot/i }));
    expect(onCreateSnapshot).toHaveBeenCalledTimes(1);
  });

  it("displays blocking validation errors with jump-to-section buttons", () => {
    const onJumpToStep = vi.fn();

    render(
      <ExperimentReviewPanel
        config={BASE_CONFIG}
        validationResult={{
          ready_for_training: false,
          errors: [
            {
              section: "split",
              code: "SPLIT_INFEASIBLE",
              message: "Minority class too small for stratified split.",
            },
          ],
          warnings: [],
          info: [],
        }}
        onJumpToStep={onJumpToStep}
        onValidate={vi.fn()}
        onSaveDraft={vi.fn()}
        onCreateSnapshot={vi.fn()}
      />
    );

    expect(screen.getByText(/Not Ready for Training/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Go to split/i }));
    expect(onJumpToStep).toHaveBeenCalledWith(5);
  });
});
