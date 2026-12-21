import type { Contrast, Method, Reconstruction, ScanDetail, ScanList, Speed, View } from "./api-types";

const BASE = "/api/v1";

/** The API's error body: {"error": {"code", "message"}}. */
export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(BASE + path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(
      response.status,
      body?.error?.code ?? "NETWORK_ERROR",
      body?.error?.message ?? `The API answered ${response.status}. Is it running on port 8000?`,
    );
  }
  return response.json();
}

export const api = {
  // At most 90 files per contrast (30 people, up to 3 repeats) fit in one page of 100.
  listScans: (contrast: Contrast) => request<ScanList>(`/scans?contrast=${contrast}&limit=100`),
  getScan: (scanId: string) => request<ScanDetail>(`/scans/${encodeURIComponent(scanId)}`),
  startReconstruction: (scanId: string, speed: Speed, method: Method) =>
    request<Reconstruction>("/reconstructions", {
      method: "POST",
      body: JSON.stringify({ scan_id: scanId, speed, method }),
    }),
  getReconstruction: (id: string) => request<Reconstruction>(`/reconstructions/${id}`),
  imageUrl: (id: string, slice: number, view: View) => `${BASE}/reconstructions/${id}/slices/${slice}/${view}`,
};
