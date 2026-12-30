import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import DatasetListCard from "./DatasetListCard.jsx";

const SAMPLE_DATASET = {
  id: "11111111-1111-4111-8111-111111111111",
  display_name: "Customer Churn",
  original_filename: "customer_churn.csv",
  file_format: "csv",
  file_size_bytes: 2048,
  sha256_checksum: "a".repeat(64),
  row_count: 150,
  column_count: 8,
  status: "ready",
  created_at: "2026-12-30T10:00:00Z",
  updated_at: "2026-12-30T10:00:00Z",
};

function makeApi(overrides = {}) {
  return {
    listDatasets: vi.fn().mockResolvedValue({
      items: [SAMPLE_DATASET],
      pagination: { total: 1, limit: 10, offset: 0, has_more: false },
    }),
    renameDataset: vi.fn().mockResolvedValue({
      ...SAMPLE_DATASET,
      display_name: "Renamed Churn",
    }),
    deleteDataset: vi.fn().mockResolvedValue({
      id: SAMPLE_DATASET.id,
      deleted: true,
      message: "Dataset deleted successfully.",
    }),
    getDatasetDownloadUrl: (id) => `/api/datasets/${id}/download`,
    ...overrides,
  };
}

describe("DatasetListCard", () => {
  it("renders empty state and error retry state cleanly", async () => {
    const api = makeApi({
      listDatasets: vi
        .fn()
        .mockRejectedValueOnce(new Error("Backend unreachable"))
        .mockResolvedValueOnce({
          items: [],
          pagination: { total: 0, limit: 10, offset: 0, has_more: false },
        }),
    });

    render(<DatasetListCard api={api} />);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Backend unreachable/i);
    });

    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));

    await waitFor(() => {
      expect(screen.getByText(/No datasets uploaded yet/i)).toBeInTheDocument();
    });
  });

  it("displays dataset metadata, shared Open Dataset route, Download link, Rename, and Delete confirmation", async () => {
    const api = makeApi();
    render(<DatasetListCard api={api} />);

    await waitFor(() => {
      expect(screen.getByText("Customer Churn")).toBeInTheDocument();
    });

    expect(screen.getByText("csv")).toBeInTheDocument();
    expect(screen.getByText("2.0 KB")).toBeInTheDocument();
    expect(screen.getByText("150")).toBeInTheDocument();
    expect(screen.getByText("8")).toBeInTheDocument();
    expect(screen.getByText("ready")).toBeInTheDocument();

    const openLink = screen.getByRole("link", { name: /Open Dataset/i });
    expect(openLink).toHaveAttribute(
      "href",
      `#/datasets/${SAMPLE_DATASET.id}`
    );

    const downloadLink = screen.getByRole("link", { name: /Download/i });
    expect(downloadLink).toHaveAttribute(
      "href",
      `/api/datasets/${SAMPLE_DATASET.id}/download`
    );

    // Rename validation & save
    fireEvent.click(screen.getByRole("button", { name: /Rename/i }));
    const renameInput = screen.getByLabelText(/New display name/i);
    fireEvent.change(renameInput, { target: { value: "../bad" } });
    fireEvent.click(screen.getByRole("button", { name: /Save/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(/path separators/i);

    fireEvent.change(renameInput, { target: { value: "Renamed Churn" } });
    fireEvent.click(screen.getByRole("button", { name: /Save/i }));
    await waitFor(() => {
      expect(screen.getByText("Renamed Churn")).toBeInTheDocument();
    });
    expect(api.renameDataset).toHaveBeenCalledWith(SAMPLE_DATASET.id, "Renamed Churn");

    // Delete confirmation
    fireEvent.click(screen.getByRole("button", { name: /^Delete$/i }));
    expect(screen.getByRole("button", { name: /Confirm Delete/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Confirm Delete/i }));

    await waitFor(() => {
      expect(api.deleteDataset).toHaveBeenCalledWith(SAMPLE_DATASET.id);
    });
  });

  it("supports pagination controls for Next and Previous pages", async () => {
    const listDatasets = vi
      .fn()
      .mockResolvedValueOnce({
        items: [SAMPLE_DATASET],
        pagination: { total: 2, limit: 1, offset: 0, has_more: true },
      })
      .mockResolvedValueOnce({
        items: [{ ...SAMPLE_DATASET, id: "22222222-2222-4222-8222-222222222222", display_name: "Page 2 Data" }],
        pagination: { total: 2, limit: 1, offset: 1, has_more: false },
      });

    render(<DatasetListCard pageSize={1} api={makeApi({ listDatasets })} />);

    await waitFor(() => {
      expect(screen.getByText("Showing 1–1 of 2")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Next/i }));

    await waitFor(() => {
      expect(screen.getByText("Page 2 Data")).toBeInTheDocument();
    });
    expect(listDatasets).toHaveBeenLastCalledWith(
      expect.objectContaining({ limit: 1, offset: 1 })
    );
  });

  it("does not trigger an infinite fetch loop when using the default api prop", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      json: async () => ({
        items: [SAMPLE_DATASET],
        pagination: { total: 1, limit: 10, offset: 0, has_more: false },
      }),
    });

    try {
      render(<DatasetListCard />);

      await waitFor(() => {
        expect(screen.getByText("Customer Churn")).toBeInTheDocument();
      });

      // Give React an extra tick to confirm no follow-up loop fires.
      await new Promise((resolve) => setTimeout(resolve, 30));
      expect(fetchSpy).toHaveBeenCalledTimes(1);
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it("resets pagination to page 1 when refreshToken increments after a new upload", async () => {
    const listDatasets = vi
      .fn()
      .mockResolvedValueOnce({
        items: [SAMPLE_DATASET],
        pagination: { total: 2, limit: 1, offset: 0, has_more: true },
      })
      .mockResolvedValueOnce({
        items: [{ ...SAMPLE_DATASET, id: "22222222-2222-4222-8222-222222222222", display_name: "Older" }],
        pagination: { total: 2, limit: 1, offset: 1, has_more: false },
      })
      .mockResolvedValueOnce({
        items: [{ ...SAMPLE_DATASET, id: "33333333-3333-4333-8333-333333333333", display_name: "Newest Upload" }],
        pagination: { total: 3, limit: 1, offset: 0, has_more: true },
      });

    const api = makeApi({ listDatasets });
    const { rerender } = render(<DatasetListCard pageSize={1} refreshToken={0} api={api} />);

    await waitFor(() => {
      expect(screen.getByText("Customer Churn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Next/i }));
    await waitFor(() => {
      expect(screen.getByText("Older")).toBeInTheDocument();
    });

    rerender(<DatasetListCard pageSize={1} refreshToken={1} api={api} />);
    await waitFor(() => {
      expect(screen.getByText("Newest Upload")).toBeInTheDocument();
    });
    expect(listDatasets).toHaveBeenLastCalledWith(
      expect.objectContaining({ limit: 1, offset: 0 })
    );
  });
});
