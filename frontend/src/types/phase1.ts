export type DetectionMethod = "haar_calibrated" | "haar_raw" | "skin" | "auto";

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  width: number;
  height: number;
}

export interface DetectionResponse {
  found: boolean;
  method_used: string;
  is_grayscale: boolean;
  inference_ms: number;
  box: Box | null;
  annotated_image_base64: string;
  cropped_face_base64: string | null;
  skin_mask_base64?: string | null;
  cleaned_mask_base64?: string | null;
}

export interface HealthResponse {
  status: string;
  dataset_accessible: boolean;
}

export interface DatasetSummary {
  total_images: number;
  subjects: number;
  images_per_subject: number | Record<string, number>;
  subject_ids: number[];
  gt_box_stats: {
    width: { min: number; max: number; mean: number };
    height: { min: number; max: number; mean: number };
  };
  missing_full_images: number;
  missing_cropped_images: number;
}

export interface SampleResponse {
  subject: number;
  img_no: number;
  lab_no: number;
  gt_box: Box;
  full_path: string;
  crop_path: string;
  image_size: { width: number; height: number };
  image_base64: string;
  official_crop_base64?: string | null;
  annotated_image_base64?: string | null;
  detection?: { found: boolean; method_used: string; box: Box | null } | null;
}

export interface SubjectImage {
  subject: number;
  img_no: number;
  lab_no: number;
  gt_box: Box;
  full_path: string;
  crop_path: string;
  thumbnail_base64: string;
  official_crop_base64?: string | null;
  annotated_image_base64?: string | null;
  detection?: {
    found: boolean;
    method_used: string;
    box: Box | null;
    iou: number;
  } | null;
}

export interface SubjectResponse {
  subject: number;
  images: SubjectImage[];
}

export interface BenchmarkRow {
  method: string;
  "found %": number;
  "correct (IoU>=0.5) %": number;
  "center inside GT %": number;
  "mean IoU": number;
  "ms / image": number;
}

export interface FailureCase {
  subject: number;
  img_no: number;
  iou: number;
  gt_box: [number, number, number, number];
  pred_box: [number, number, number, number] | null;
  method?: string;
}

export interface BenchmarkResponse {
  table: BenchmarkRow[];
  worst_cases: Record<string, FailureCase[]>;
  min_iou: number;
}

export interface DetectionTuning {
  cr_min?: number;
  cr_max?: number;
  cb_min?: number;
  cb_max?: number;
  y_min?: number;
  scale_factor?: number;
  min_neighbors?: number;
  ws?: number;
  hs?: number;
  dy?: number;
}
