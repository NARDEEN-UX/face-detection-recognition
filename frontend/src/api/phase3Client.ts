import { API_BASE_URL } from "./phase1Client";
import type { EigenfacePage, KAnalysis, Phase3Summary, ReconstructionResponse } from "../types/phase3";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try { const body = await response.json() as { detail?: string }; if (body.detail) detail = body.detail; } catch { /* retain HTTP status */ }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

function artifactQuery(artifactId: string | null) {
  return artifactId ? `&artifact_id=${encodeURIComponent(artifactId)}` : "";
}

export function getPhase3Summary(artifactId: string | null = null) {
  return request<Phase3Summary>(`/api/v1/phase3/summary${artifactId ? `?artifact_id=${encodeURIComponent(artifactId)}` : ""}`);
}
export function getEigenfaces(page: number, pageSize = 16, artifactId: string | null = null) {
  return request<EigenfacePage>(`/api/v1/phase3/eigenfaces?page=${page}&page_size=${pageSize}${artifactQuery(artifactId)}`);
}
export function getKAnalysis(artifactId: string | null = null) {
  return request<KAnalysis>(`/api/v1/phase3/k-analysis${artifactId ? `?artifact_id=${encodeURIComponent(artifactId)}` : ""}`);
}
export function savePcaComponents(k: number, artifactId: string | null = null) {
  return request<{ artifact_id: string; k: number; training_samples: number; known_test_samples: number; unknown_samples: number }>("/api/v1/phase3/components", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ k, artifact_id: artifactId }),
  });
}
export function reconstructFace(datasetSplit: "train" | "known_test" | "unknown", index: number, k: number, skip = 0, artifactId: string | null = null) {
  return request<ReconstructionResponse>("/api/v1/phase3/reconstruct", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_split: datasetSplit, index, k, skip, artifact_id: artifactId }),
  });
}

export function reconstructUploadedFace(file: File, k: number, skip = 0, artifactId: string | null = null) {
  const form = new FormData();
  form.append("file", file);
  form.append("k", String(k));
  form.append("skip", String(skip));
  if (artifactId) form.append("artifact_id", artifactId);
  return request<ReconstructionResponse>("/api/v1/phase3/reconstruct", {
    method: "POST",
    body: form,
  });
}
