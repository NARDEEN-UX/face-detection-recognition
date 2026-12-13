import { API_BASE_URL } from "./phase1Client";
import type { Phase2Comparison, Phase2Prep, Phase2Preview, Phase2Split, Phase2SplitApplyResult, Phase2SplitPreview, Phase2Summary } from "../types/phase2";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try { const body = await response.json() as { detail?: string }; if (body.detail) detail = body.detail; } catch { /* retain HTTP status */ }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function getPhase2Summary() {
  return request<Phase2Summary>("/api/v1/phase2/summary");
}

export function getPhase2Preview(payload: { subject: number; img_no: number } & Partial<Phase2Prep>): Promise<Phase2Preview>;
export function getPhase2Preview(file: File, prep: Partial<Phase2Prep>): Promise<Phase2Preview>;
export function getPhase2Preview(payload: ({ subject: number; img_no: number } & Partial<Phase2Prep>) | File, prep: Partial<Phase2Prep> = {}) {
  if (payload instanceof File) {
    const form = new FormData();
    form.append("file", payload);
    Object.entries(prep).forEach(([key, value]) => form.append(key, String(value)));
    return request<Phase2Preview>("/api/v1/phase2/preview", { method: "POST", body: form });
  }
  return request<Phase2Preview>("/api/v1/phase2/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getPhase2Comparison(force = false) {
  return request<Phase2Comparison>(`/api/v1/phase2/compare-options?force=${force}`);
}

export function getPhase2SplitPreview(split: Phase2Split) {
  return request<Phase2SplitPreview>("/api/v1/phase2/split-preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(split),
  });
}

export function applyPhase2Split(split: Phase2Split) {
  return request<Phase2SplitApplyResult>("/api/v1/phase2/split/apply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(split),
  });
}
