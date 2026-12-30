import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import SearchSpaceEditor from "./SearchSpaceEditor.jsx";
import { countValidGridCombinations } from "./optimizationUtils.js";

const MOCK_SVC_SPACE = {
  model_id: "svc",
  display_name: "Support Vector Classifier",
  task_family: "classification",
  available: true,
  dependency_note: null,
  conditional_notes: ["gamma applies only when kernel is rbf, poly, or sigmoid."],
  params: [
    {
      name: "C",
      param_type: "float",
      distribution: "log",
      default: 1.0,
      description: "Regularization parameter.",
      low: 0.01,
      high: 100.0,
      step: null,
      choices: [],
      grid_values: [0.1, 1.0],
      nullable: false,
      enabled_by_default: true,
      conditional_on: null,
      conditional_values: [],
    },
    {
      name: "kernel",
      param_type: "choice",
      distribution: "categorical",
      default: "rbf",
      description: "Kernel type.",
      low: null,
      high: null,
      step: null,
      choices: ["linear", "rbf"],
      grid_values: ["linear", "rbf"],
      nullable: false,
      enabled_by_default: true,
      conditional_on: null,
      conditional_values: [],
    },
    {
      name: "gamma",
      param_type: "choice",
      distribution: "categorical",
      default: "scale",
      description: "Kernel coefficient.",
      low: null,
      high: null,
      step: null,
      choices: ["scale", "auto"],
      grid_values: ["scale", "auto"],
      nullable: false,
      enabled_by_default: true,
      conditional_on: "kernel",
      conditional_values: ["rbf", "poly", "sigmoid"],
    },
  ],
};

describe("SearchSpaceEditor", () => {
  it("computes exact conditional-aware Grid Search combination counts", () => {
    // C (2) * [linear (1) + rbf * gamma (2)] = 2 * 3 = 6 combinations (NOT 2*2*2=8!)
    expect(countValidGridCombinations(MOCK_SVC_SPACE, {})).toBe(6);
  });

  it("renders conditional badge, live grid count, and supports Reset to Recommended", async () => {
    const onChange = vi.fn();
    const api = {
      fetchModelSearchSpace: vi.fn().mockResolvedValue(MOCK_SVC_SPACE),
    };

    render(
      <SearchSpaceEditor
        selectedModelIds={["svc"]}
        method="grid_search"
        maxGridCombinations={20}
        searchSpacesByModel={{ svc: { C: { grid_values: [0.1, 1.0, 10.0] } } }}
        onChangeSearchSpaces={onChange}
        api={api}
      />
    );

    await waitFor(() => {
      expect(screen.getByText("Support Vector Classifier")).toBeInTheDocument();
    });

    // Conditional badge displayed
    expect(screen.getByText(/Active when kernel in \[rbf, poly, sigmoid\]/i)).toBeInTheDocument();
    // 3 * (1 + 2) = 9 combinations
    expect(screen.getByText("9 grid combo(s)")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Reset to Recommended/i }));
    expect(onChange).toHaveBeenCalledWith({});
  });

  it("displays trial budget rather than total space combinations for Random Search", async () => {
    const api = {
      fetchModelSearchSpace: vi.fn().mockResolvedValue(MOCK_SVC_SPACE),
    };

    render(
      <SearchSpaceEditor
        selectedModelIds={["svc"]}
        method="random_search"
        maxTrials={25}
        maxTrialsPerModel={12}
        searchSpacesByModel={{}}
        onChangeSearchSpaces={vi.fn()}
        api={api}
      />
    );

    await waitFor(() => {
      expect(screen.getByText("Support Vector Classifier")).toBeInTheDocument();
    });
    expect(screen.getByText(/Configured Trial Budget/i)).toBeInTheDocument();
    expect(screen.getByText(/25/)).toBeInTheDocument();
  });
});
