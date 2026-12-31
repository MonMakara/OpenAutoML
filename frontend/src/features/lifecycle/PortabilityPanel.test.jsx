import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import PortabilityPanel from "./PortabilityPanel.jsx";

afterEach(cleanup);

describe("PortabilityPanel", () => {
  it("renders safe export links and requires review confirmation before creating draft import", async () => {
    const api = {
      importExperimentConfig: vi
        .fn()
        .mockResolvedValueOnce({
          valid: true,
          import_kind: "experiment_config",
          errors: [],
          warnings: ["Dataset checksum differs; verify target column."],
          security_notice: "Parsed strictly as declarative JSON.",
        })
        .mockResolvedValueOnce({
          experiment_id: "exp-new-1",
          name: "Imported Baseline",
          status: "draft",
        }),
    };

    render(<PortabilityPanel experimentId="exp-1" datasetId="ds-1" api={api} />);

    expect(screen.getByRole("link", { name: "Export JSON Config" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Export CSV Metrics" })).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Declarative JSON Payload"), {
      target: { value: '{"export_type":"experiment_config"}' },
    });
    fireEvent.click(screen.getByRole("button", { name: "Validate & Preview Import" }));

    expect(await screen.findByText(/VALID \(Ready for Review\)/i)).toBeTruthy();

    const createBtn = screen.getByRole("button", { name: "Create Local Draft Experiment" });
    expect(createBtn.disabled).toBe(true);

    fireEvent.click(screen.getByRole("checkbox"));
    expect(createBtn.disabled).toBe(false);

    fireEvent.click(createBtn);
    await waitFor(() => expect(screen.getByText(/Imported Baseline/i)).toBeTruthy());
  });
});
