import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import {
  IcePlotChart,
  ImportanceBarChart,
  LocalWaterfallChart,
  PartialDependenceChart,
  ShapSummaryChart,
  SignedCoefficientChart,
} from "./ExplainabilityCharts.jsx";

describe("ExplainabilityCharts", () => {
  it("renders accessible SVG charts for importance, coefficients, SHAP, local, PDP, and ICE", () => {
    render(
      <div>
        <ImportanceBarChart
          data={{
            method: "permutation_importance",
            display_name: "Permutation",
            metric: "f1",
            importances: [{ feature: "age", importance_mean: 0.25, importance_std: 0.02 }],
            limitations: ["Correlated features may share importance."],
          }}
        />
        <SignedCoefficientChart
          data={{
            output_space: "log_odds",
            target_class: "yes",
            coefficients: [{ feature: "num__age", coefficient: -0.45 }],
          }}
        />
        <ShapSummaryChart
          data={{
            explainer_type: "linear_explainer",
            output_space: "log_odds",
            background_sample_size: 20,
            explained_count: 10,
            beeswarm: [
              {
                feature: "num__age",
                points: [{ shap_value: 0.3, normalized_feature_value: 0.8 }],
              },
            ],
          }}
        />
        <LocalWaterfallChart
          data={{
            output_space: "log_odds",
            base_value: -0.2,
            explained_output_value: 0.5,
            waterfall: {
              steps: [{ feature: "num__age", contribution: 0.7 }],
            },
          }}
        />
        <PartialDependenceChart
          data={{
            kind: "1d_numeric",
            features: ["age"],
            output_space: "probability",
            grid_values: [20, 40, 60],
            average_predictions: [0.2, 0.5, 0.8],
            reference_sample_size: 20,
            reference_partition: "train",
          }}
        />
        <IcePlotChart
          data={{
            feature: "age",
            output_space: "probability",
            sample_size: 2,
            original_count: 10,
            partition: "validation",
            centered: false,
            pdp_curve: [0.2, 0.6],
            curves: [
              { observation_index: 0, values: [0.1, 0.5] },
              { observation_index: 1, values: [0.3, 0.7] },
            ],
          }}
        />
      </div>
    );

    expect(screen.getAllByRole("img")).toHaveLength(6);
    expect(screen.getByText(/Explainer: linear_explainer/i)).toBeInTheDocument();
    expect(screen.getByText(/Sampled curves: 2 of 10/i)).toBeInTheDocument();
  });
});
