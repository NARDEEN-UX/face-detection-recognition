export type ModelType =
  | "svm"
  | "logistic_regression"
  | "knn"
  | "lda"
  | "random_forest"
  | "extra_trees";

export type ModelParameters = Record<string, string | number | null>;

export interface TrainedModel {
  model_id: string;
  model_type: ModelType;
  model_label: string;
  parameters: ModelParameters;
  threshold: number;
  calibration: {
    youden_j: number;
    known_true_accept_rate: number;
    unknown_false_accept_rate: number;
  };
  training_samples: number;
  feature_count: number;
  generated_at: string;
  reused: boolean;
}

export interface ModelOptions {
  models: Array<{
    model_type: ModelType;
    label: string;
    default_parameters: ModelParameters;
  }>;
  threshold_objective: string;
  threshold_range: [number, number];
}
