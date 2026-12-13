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

export interface Phase2ComparisonRow {
  option: string;
  he: Equalization;
  norm: "scale01" | "zscore";
  mask: boolean;
  "1-NN accuracy %": number;
  "separability ratio": number;
}

export interface Phase2Comparison {
  table: Phase2ComparisonRow[];
  samples: Array<{ he: Equalization; images: string[] }>;
}

export interface Phase2SplitPreview {
  split: Phase2Split;
  counts: { train: number; known_test: number; unknown_test: number };
  role_matrix: number[][];
  role_legend: { unknown: 0; train: 1; test: 2 };
}

export interface Phase2SplitApplyResult {
  split: Phase2Split;
  counts: { train: number; known_test: number; unknown_test: number };
  k: number;
  pca_components_clamped: boolean;
}
