import { request } from "./phase1Client";
import type { DetectionMethod, ImageRecognitionResponse, Phase4Summary, ThresholdOptions } from "../types/phase4";

export function getPhase4Summary(): Promise<Phase4Summary> {
  return request<Phase4Summary>("/api/v1/phase4/summary");
}

export function getThresholdOptions(): Promise<ThresholdOptions> {
  return request<ThresholdOptions>("/api/v1/phase4/threshold-options");
}

export function recognizeImage(
  file: File,
  threshold: number,
  modelId?: string,
  method: DetectionMethod = "auto",
): Promise<ImageRecognitionResponse> {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams({ threshold: String(threshold), method });
  if (modelId) params.set("model_id", modelId);
  return request<ImageRecognitionResponse>(`/api/v1/phase4/recognize-image?${params.toString()}`, {
    method: "POST",
    body: form,
  });
}
