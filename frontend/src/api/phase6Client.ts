import { request } from "./phase1Client";
import type { EvaluationResult } from "../types/phase6";

export function evaluateModel(modelId: string | null, force = false): Promise<EvaluationResult> {
  return request<EvaluationResult>(`/api/v1/phase6/evaluate?force=${force}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
}
