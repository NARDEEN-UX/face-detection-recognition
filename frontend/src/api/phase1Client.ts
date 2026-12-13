import type {
  BenchmarkResponse,
  DatasetSummary,
  DetectionMethod,
  DetectionResponse,
  DetectionTuning,
  HealthResponse,
  SampleResponse,
  SubjectResponse,
} from "../types/phase1";

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json() as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // Keep the HTTP status when the response is not JSON.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export async function getSummary(): Promise<DatasetSummary> {
  return request<DatasetSummary>("/api/v1/phase1/dataset/summary");
}

export async function detectImage(
  file: File,
  method: DetectionMethod,
  options: { simulateGrayscale?: boolean; includeDebug?: boolean; tuning?: DetectionTuning } = {},
): Promise<DetectionResponse> {
  const params = new URLSearchParams({
    method,
    simulate_grayscale: String(options.simulateGrayscale ?? false),
    include_debug: String(options.includeDebug ?? false),
  });
  Object.entries(options.tuning || {}).forEach(([key, value]) => {
    if (value !== undefined && value !== null) params.set(key, String(value));
  });
  const form = new FormData();
  form.append("file", file);
  return request<DetectionResponse>(`/api/v1/phase1/detect?${params.toString()}`, {
    method: "POST",
    body: form,
  });
}

export async function getSample(subject: number, imgNo: number, overlay = false, method: DetectionMethod = "haar_calibrated") {
  return request<SampleResponse>(`/api/v1/phase1/dataset/sample/${subject}/${imgNo}?overlay=${overlay}&method=${method}`);
}

export async function getSubject(subject: number, overlay = false, method: DetectionMethod = "haar_calibrated") {
  return request<SubjectResponse>(`/api/v1/phase1/dataset/subject/${subject}?overlay=${overlay}&method=${method}&thumbnail_width=280`);
}

export async function getBenchmark(force = false) {
  return request<BenchmarkResponse>(`/api/v1/phase1/benchmark?force=${force}`);
}

export function dataUriToFile(dataUri: string, filename: string): File {
  const [header, encoded] = dataUri.split(",");
  const mime = header.match(/data:(.*?);base64/)?.[1] || "image/jpeg";
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return new File([bytes], filename, { type: mime });
}

export { request };
