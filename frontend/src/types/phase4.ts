import type { Box } from "./phase1";

export type DetectionMethod = "auto" | "haar_calibrated" | "haar_raw" | "skin";

export interface Phase4Summary {
  method: string;
  feature_count: number;
  training_samples: number;
  known_test_samples: number;
  unknown_samples: number;
  known_identities: number[];
  unknown_identities: number[];
  unknown_calibration_identities: number[];
  unknown_evaluation_identities: number[];
  unknown_split_seed: number;
  default_threshold: number;
}

export interface ThresholdOptions {
  default_threshold: number;
  objective: string;
  youden_j: number;
  known_true_accept_rate: number;
  unknown_false_accept_rate: number;
  candidates: Array<{ threshold: number; youden_j: number }>;
}

export interface ImageRecognitionResponse {
  found: boolean;
  method_used: string;
  inference_ms: number;
  box: Box | null;
  cropped_face_base64: string | null;
  recognition: {
    status: "no_face" | "accepted" | "rejected";
    predicted_label: number | null;
    nearest_label: number | null;
    minimum_distance: number | null;
    threshold: number | null;
    known: boolean | null;
    score?: number | null;
    model_id?: string | null;
    model_type?: string | null;
  };
}
