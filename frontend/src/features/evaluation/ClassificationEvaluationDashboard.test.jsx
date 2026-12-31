import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import ClassificationEvaluationDashboard from "./ClassificationEvaluationDashboard.jsx";

const MOCK_METRICS = {
  default_averaging: "binary",
  metrics: {
    f1: { value: 0.85, direction: "maximize", averaging: "binary", available: true, definition: "Harmonic mean." },
    log_loss: { value: null, direction: "minimize", averaging: null, available: false, unavailable_reason: "No probabilities." },
  },
  per_class: [
    { class_label: "no", is_positive_class: false, support: 10, predicted_count: 11, precision: 0.82, recall: 0.9, f1: 0.86, specificity: 0.8 },
    { class_label: "yes", is_positive_class: true, support: 10, predicted_count: 9, precision: 0.89, recall: 0.8, f1: 0.84, specificity: 0.9 },
  ],
  averages: {
    binary: { averaging: "binary", precision: 0.89, recall: 0.8, f1: 0.84, support: 20 },
    macro: { averaging: "macro", precision: 0.855, recall: 0.85, f1: 0.85, support: 20 },
  },
};

const MOCK_DIAG = {
  confusion_matrix: {
    displayed_classes: ["no", "yes"],
    matrices: { raw: [[9, 1], [2, 8]], true: [[0.9, 0.1], [0.2, 0.8]], pred: [[0.82, 0.11], [0.18, 0.89]], all: [[0.45, 0.05], [0.1, 0.4]] },
    normalization_labels: { raw: "Raw counts", true: "Normalized by actual" },
    binary_breakdown: { tp: 8, tn: 9, fp: 1, fn: 2 },
  },
  roc: {
    available: true,
    score_source: "predict_proba",
    score_note: "From probabilities.",
    curves: [{ class_label: "yes", auc: 0.92, points: [{ fpr: 0, tpr: 0 }, { fpr: 0.1, tpr: 0.9 }, { fpr: 1, tpr: 1 }] }],
  },
  precision_recall: {
    available: true,
    convention_note: "AP vs trapezoidal PR-AUC differ.",
    curves: [{ class_label: "yes", average_precision: 0.91, trapezoidal_pr_auc: 0.90, prevalence: 0.5, points: [{ recall: 0, precision: 1 }, { recall: 1, precision: 0.5 }] }],
  },
  calibration: { available: false, reason: "No genuine probabilities." },
  threshold_analysis: {
    available: true,
    selection_allowed: false,
    score_type: "probability",
    default_threshold: 0.5,
    default_operating_point: { f1: 0.84 },
    points: [{ threshold: 0.2, f1: 0.7 }, { threshold: 0.5, f1: 0.84 }, { threshold: 0.8, f1: 0.6 }],
  },
  errors: {
    available: true,
    total_observations: 20,
    incorrect_count: 3,
    disclaimer: "Observational only.",
    examples: [{ row_index: 5, actual_class: "yes", predicted_class: "no", error_type: "false_negative", predicted_confidence: 0.77 }],
  },
};

describe("ClassificationEvaluationDashboard", () => {
  it("renders report, confusion matrix normalization switch, ROC/PR SVGs, unavailable calibration, and errors", () => {
    render(<ClassificationEvaluationDashboard metricsData={MOCK_METRICS} diagnosticsData={MOCK_DIAG} />);

    expect(screen.getByText("Classification Metrics Summary")).toBeInTheDocument();
    expect(screen.getByText("No probabilities.")).toBeInTheDocument();
    expect(screen.getByText("TP: 8")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /ROC curve for yes/i })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Precision-Recall curve for yes/i })).toBeInTheDocument();
    expect(screen.getByText(/No genuine probabilities/i)).toBeInTheDocument();
    expect(screen.getByText(/Threshold optimization disabled on held-out test/i)).toBeInTheDocument();
    expect(screen.getByText(/Misclassification Analysis \(3 errors \/ 20 rows\)/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Confusion matrix normalization"), {
      target: { value: "true" },
    });
    expect(screen.getByText("Normalized by actual")).toBeInTheDocument();
  });
});
