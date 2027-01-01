import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import PredictionWorkspacePage from "./PredictionWorkspacePage.jsx";

afterEach(cleanup);

describe("PredictionWorkspacePage", () => {
  it("loads schema-driven form, fills synthetic example, predicts, and explains classification result", async () => {
    const api = {
      listRegisteredModels: vi.fn().mockResolvedValue({
        items: [
          {
            id: "rm-1",
            name: "Student Classifier",
            problem_type: "binary_classification",
            target_column: "result",
          },
        ],
      }),
      getRegisteredModel: vi.fn().mockResolvedValue({
        id: "rm-1",
        preferred_version_id: "mv-1",
        versions: [
          {
            id: "mv-1",
            version_number: 1,
            model_display_name: "Logistic Regression",
            lifecycle_state: "preferred",
          },
        ],
      }),
      getModelVersionInputSchema: vi.fn().mockResolvedValue({
        original_input_features: [
          {
            name: "hours",
            data_type: "numerical",
            nullable: true,
            observed_min: 1,
            observed_max: 20,
            missing_value_handling: "median_imputation",
          },
          {
            name: "plan",
            data_type: "categorical",
            nullable: true,
            allowed_categories: ["basic", "pro"],
            missing_value_handling: "most_frequent_imputation",
          },
        ],
        synthetic_example: { hours: 10, plan: "pro" },
      }),
      predictModelVersion: vi.fn().mockResolvedValue({
        model_version_id: "mv-1",
        problem_type: "binary_classification",
        target_column: "result",
        prediction: "Pass",
        probabilities: { Fail: 0.12, Pass: 0.88 },
        probability_source: "estimator_predict_proba",
        probability_note: "Estimated likelihoods, not guaranteed correctness.",
        decision_threshold_applied: 0.5,
        positive_class: "Pass",
        warnings: [],
        timestamp: "2027-01-01T00:00:00Z",
        duration_ms: 4.2,
      }),
      explainModelVersionPrediction: vi.fn().mockResolvedValue({
        background_source: "training_partition",
        output_space_disclosures: ["Explains underlying estimator output space."],
        explanation: { method: "linear", output_space: "log_odds", contributions: [] },
      }),
    };

    render(<PredictionWorkspacePage api={api} />);

    expect(await screen.findByLabelText(/hours/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Fill Synthetic Example" }));
    fireEvent.click(screen.getByRole("button", { name: "Run Prediction" }));

    expect((await screen.findAllByText("Pass")).length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByRole("img", { name: /Predicted class probability distribution/i })
    ).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Explain Prediction" }));
    await waitFor(() => expect(screen.getByText("Local Prediction Explanation")).toBeTruthy());
  });

  it("displays regression predictions with original units and no fake intervals", async () => {
    const api = {
      listRegisteredModels: vi.fn().mockResolvedValue({
        items: [
          {
            id: "rm-reg",
            name: "Price Estimator",
            problem_type: "regression",
            target_column: "price",
          },
        ],
      }),
      getRegisteredModel: vi.fn().mockResolvedValue({
        id: "rm-reg",
        preferred_version_id: "mv-reg",
        versions: [
          {
            id: "mv-reg",
            version_number: 1,
            model_display_name: "Ridge Regression",
            lifecycle_state: "preferred",
          },
        ],
      }),
      getModelVersionInputSchema: vi.fn().mockResolvedValue({
        original_input_features: [
          { name: "sqft", data_type: "numerical", nullable: false, observed_min: 500, observed_max: 3500 },
        ],
        synthetic_example: { sqft: 1500 },
      }),
      predictModelVersion: vi.fn().mockResolvedValue({
        model_version_id: "mv-reg",
        problem_type: "regression",
        target_column: "price",
        prediction: 325000.5,
        target_units_note: "Predicted value is reported in the original target units.",
        uncertainty_note: "Point prediction only; prediction intervals are not estimated.",
        warnings: [
          { code: "OUT_OF_RANGE_INPUT", severity: "warning", message: "sqft is above observed training range." },
        ],
        timestamp: "2027-01-01T00:00:00Z",
        duration_ms: 2.1,
      }),
      explainModelVersionPrediction: vi.fn(),
    };

    render(<PredictionWorkspacePage api={api} />);
    expect(await screen.findByLabelText(/sqft/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Fill Synthetic Example" }));
    fireEvent.click(screen.getByRole("button", { name: "Run Prediction" }));

    expect(await screen.findByText("325000.5000")).toBeTruthy();
    expect(screen.getByText(/no unverified prediction interval claimed/i)).toBeTruthy();
    expect(screen.getByText(/above observed training range/i)).toBeTruthy();
  });
});
