import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import VisualPipelinePanel from "./VisualPipelinePanel.jsx";

describe("VisualPipelinePanel", () => {
  it("renders ordered nodes, enforces cross-stage reorder guard, and triggers toggle/remove", () => {
    const onToggleStep = vi.fn();
    const onRemoveStep = vi.fn();
    const onMoveStep = vi.fn();

    const config = {
      target_column: "churn",
      steps: [
        {
          id: "s1",
          category: "missing_values",
          operation: "impute_median",
          columns: ["age"],
          params: {},
          enabled: true,
          name: "Median Imputation",
        },
        {
          id: "s2",
          category: "scaling",
          operation: "standard_scale",
          columns: ["age"],
          params: {},
          enabled: true,
          name: "StandardScaler",
        },
      ],
    };

    render(
      <VisualPipelinePanel
        config={config}
        stageOrder={{ missing_values: 30, scaling: 80 }}
        validationResult={{ valid: true, errors: [], warnings: [] }}
        onToggleStep={onToggleStep}
        onRemoveStep={onRemoveStep}
        onMoveStep={onMoveStep}
      />
    );

    expect(screen.getByText(/Original Dataset/)).toBeInTheDocument();
    expect(screen.getByText(/Protected Target: churn/)).toBeInTheDocument();
    expect(screen.getByText(/1\. Median Imputation/)).toBeInTheDocument();
    expect(screen.getByText(/2\. StandardScaler/)).toBeInTheDocument();

    // Cross-stage move buttons must be disabled to prevent invalid dependency order.
    const upButtons = screen.getAllByRole("button", { name: "↑" });
    expect(upButtons[0]).toBeDisabled();
    expect(upButtons[1]).toBeDisabled();

    fireEvent.click(screen.getAllByRole("button", { name: "Disable" })[0]);
    expect(onToggleStep).toHaveBeenCalledWith("s1");

    fireEvent.click(screen.getAllByRole("button", { name: "Remove" })[1]);
    expect(onRemoveStep).toHaveBeenCalledWith("s2");
  });
});
