export interface SvdVerification {
  components_kept: number;
  max_rel_eigenvalue_diff: number;
  min_abs_cosine_top20: number;
  orthonormality_error: number;
  max_full_reconstruction_error: number;
}

export interface Phase3Summary {
  n_train: number;
  known_test_samples: number;
  unknown_samples: number;
  pixel_dim: number;
  total_eigenfaces: number;
  k_final: number;
  skip_final: number;
  variance_kept_pct: number;
  k90: number;
  k95: number;
  k99: number;
  k_best: number;
  svd_verification: SvdVerification;
  mean_face: string;
}

export interface EigenfacePage {
  page: number;
  page_size: number;
  total: number;
  faces: Array<{ index: number; variance_pct: number; image: string }>;
}

export interface ReconstructionResponse {
  dataset_split: string;
  index: number;
  k: number;
  skip: number;
  original: string;
  reconstruction: string;
  abs_error: string;
  mse: number;
  variance_kept_pct: number;
  projection_coeffs: number[];
}

export interface KAnalysis {
  k_list: number[];
  cumulative_variance: Array<{ k: number; variance_pct: number }>;
  mse_curves: Array<{ k: number; train: number; known_test: number; unknown: number | null }>;
  loo_accuracy_curves: Array<{ k: number; skip_0: number | null; skip_1: number | null; skip_3: number | null }>;
  scatter_pc1_pc2: {
    unknown: number[][];
    subjects: Array<{ subject: number; train: number[][]; known_test: number[][] }>;
  };
  suggested_k: { k90: number; k95: number; k99: number; k_best: number; variance_kept_pct: number };
  svd_verification: SvdVerification;
}
