import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import ModelRegistryPage from "./ModelRegistryPage.jsx";

afterEach(cleanup);

describe("ModelRegistryPage", () => {
  it("lists registered models, inspects versions, checks integrity, and loads model card", async () => {
    const api = {
      listRegisteredModels: vi.fn().mockResolvedValue({
        items: [
          {
            id: "rm-1",
            name: "Churn Classifier",
            problem_type: "binary_classification",
            target_column: "churn",
            version_count: 1,
            preferred_version: null,
          },
        ],
      }),
      createRegisteredModel: vi.fn(),
      getRegisteredModel: vi.fn().mockResolvedValue({
        id: "rm-1",
        name: "Churn Classifier",
        version_count: 1,
        versions: [
          {
            id: "mv-1",
            version_number: 1,
            model_display_name: "Logistic Regression",
            lifecycle_state: "candidate",
            artifact_checksum: "abcdef1234567890",
            experiment_id: "exp-1",
            intended_use: "",
            user_limitations: "",
          },
        ],
      }),
      registerModelVersion: vi.fn(),
      transitionModelVersionLifecycle: vi.fn().mockResolvedValue({
        id: "mv-1",
        version_number: 1,
        lifecycle_state: "validated",
      }),
      updateModelVersionNotes: vi.fn().mockResolvedValue({
        id: "mv-1",
        version_number: 1,
        intended_use: "Internal triage",
        user_limitations: "Not for regulated credit decisions",
      }),
      verifyModelVersionIntegrity: vi.fn().mockResolvedValue({
        verified: true,
        message: "SHA-256 matches stored artifact.",
      }),
      getModelCard: vi.fn().mockResolvedValue({
        auto_generated_facts: { model_id: "logistic_regression", version_number: 1 },
        user_provided_descriptions: { intended_use: "", user_limitations: "" },
        suitability_disclaimer: "Not certified for high-stakes decisions.",
      }),
    };

    render(<ModelRegistryPage api={api} />);

    expect(await screen.findByText("Churn Classifier")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Inspect" }));
    expect(await screen.findByText("Logistic Regression")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Verify SHA-256" }));
    expect(await screen.findByText(/VERIFIED \(SHA-256 match\)/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Model Card" }));
    expect(await screen.findByText("Auto-Generated Provenance Facts")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Mark Validated" }));
    await waitFor(() =>
      expect(api.transitionModelVersionLifecycle).toHaveBeenCalledWith(
        "mv-1",
        expect.objectContaining({ target_state: "validated" })
      )
    );
  });
});
