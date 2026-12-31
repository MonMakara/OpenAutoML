import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import FinalEvaluationReviewPage from "./FinalEvaluationReviewPage.jsx";

describe("FinalEvaluationReviewPage", () => {
  it("displays prior test usage warning, requires explicit confirmation, and submits held-out evaluation", async () => {
    const submitModelEvaluation = vi.fn().mockResolvedValue({ id: "eval-99" });
    const onEvaluationCreated = vi.fn();

    const api = {
      listTrainingRuns: vi.fn().mockResolvedValue({ items: [{ id: "tr-1" }] }),
      fetchTrainingRun: vi.fn().mockResolvedValue({
        id: "tr-1",
        name: "Churn Run",
        problem_type: "binary_classification",
        primary_metric: "f1",
        artifacts: [
          {
            id: "art-1",
            dataset_id: "ds-1",
            split_id: "sp-1",
            experiment_id: "exp-1",
            model_id: "logistic_regression",
            refit_partitions_used: ["train"],
            refit_row_count: 80,
            held_out_test_row_count: 20,
            sha256_checksum: "abcdef0123456789",
          },
        ],
      }),
      listOptimizationRuns: vi.fn().mockResolvedValue({ items: [] }),
      fetchOptimizationRun: vi.fn(),
      fetchHeldOutTestUsage: vi.fn().mockResolvedValue({
        previously_evaluated: true,
        prior_evaluation_count: 2,
        warning: "This held-out test partition has already been evaluated 2 time(s).",
      }),
      submitModelEvaluation,
    };

    render(
      <FinalEvaluationReviewPage api={api} onEvaluationCreated={onEvaluationCreated} />
    );

    await waitFor(() => {
      expect(screen.getByText(/Prior Test Usage Detected \(2x\)/i)).toBeInTheDocument();
    });

    const submitBtn = screen.getByRole("button", {
      name: /Confirm & Run Final Held-Out Evaluation/i,
    });
    expect(submitBtn).toBeDisabled();

    fireEvent.click(screen.getByRole("checkbox"));
    expect(submitBtn).not.toBeDisabled();

    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(submitModelEvaluation).toHaveBeenCalledWith(
        expect.objectContaining({
          artifact_id: "art-1",
          evaluation_source: "held_out_test",
          confirmed_final_evaluation: true,
        })
      );
      expect(onEvaluationCreated).toHaveBeenCalledWith({ id: "eval-99" });
    });
  });
});
