export type Equalization = "none" | "global" | "clahe";
export type Normalization = "scale01" | "zscore" | "unit";

export interface Phase2Prep {
  margin: number;
  width: number;
  height: number;
  he: Equalization;
  clip: number;
  tile: number;
  blur: number;
  mask: boolean;
  mask_scale: number;
  norm: Normalization;
}

export interface Phase2Split {
  n_unknown: number;
  n_train: number;
  seed: number;
  mode: "random" | "first n";
}

export interface Phase2Summary {
  artifact_id?: string | null;
  prep: Phase2Prep;
  split: Phase2Split;
  counts: { train: number; known_test: number; unknown_test: number };
  summary: Record<string, { images: number; identities: number; vector_length: number; mean: number; std: number }>;
  train_mean_face: string;
  random_faces: string[];
  random_face_labels?: string[];
}

export interface Phase2Preview {
  crop: string;
  gray_resized: string;
  equalized: string;
  final_preprocessed: string;
  gray_hist: number[];
  eq_hist: number[];
  cdf_before: number[];
  cdf_after: number[];
  stats: {
    vector_length: number;
    mean: number;
    std: number;
    min: number;
    max: number;
    gray_std_before: number;
    gray_std_after: number;
  };
  prep: Phase2Prep;
  box: { x1: number; y1: number; x2: number; y2: number; width: number; height: number };
  source: { subject?: number; img_no?: number; found: boolean; used_gt: boolean };
}

export interface Phase2SplitPreview {
  split: Phase2Split;
  counts: { train: number; known_test: number; unknown_test: number };
  role_matrix: number[][];
  role_legend: { unknown: 0; train: 1; test: 2 };
}

export interface Phase2SplitApplyResult {
  artifact_id: string;
  prep: Phase2Prep;
  split: Phase2Split;
  counts: { train: number; known_test: number; unknown_test: number };
  k: number;
  pca_components_clamped: boolean;
}
