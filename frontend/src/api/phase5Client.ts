import { request } from "./phase1Client";
import type { ModelOptions, ModelParameters, ModelType, TrainedModel } from "../types/phase5";

export function getModelOptions(): Promise<ModelOptions> {
  return request<ModelOptions>("/api/v1/phase5/options");
}

export function getSavedModels(): Promise<{ models: TrainedModel[] }> {
  return request<{ models: TrainedModel[] }>("/api/v1/phase5/models");
}

export function trainModel(
  modelType: ModelType,
  parameters: ModelParameters,
  force = false,
): Promise<TrainedModel> {
  return request<TrainedModel>("/api/v1/phase5/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_type: modelType, parameters, force }),
  });
}
