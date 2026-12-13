export interface EvaluationResult {
  method: string;
  model_id?: string;
  model_type?: string;
  parameters?: Record<string, string | number | null>;
  threshold: number;
  generated_at: string;
  sample_counts: {
    known_test: number;
    unknown_calibration: number;
    unknown_evaluation: number;
  };
  closed_set: {
    accuracy: number;
    macro_precision: number;
    macro_recall: number;
    macro_f1: number;
    correct: number;
    samples: number;
    labels: number[];
    confusion_matrix: number[][];
  };
  open_set: {
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    specificity: number;
    false_accept_rate: number;
    false_reject_rate: number;
    confusion_matrix: number[][];
    labels: string[];
  };
  calibration: {
    objective: string;
    youden_j: number;
    known_true_accept_rate: number;
    unknown_false_accept_rate: number;
    unknown_calibration_identities: number[];
    unknown_evaluation_identities: number[];
  };
  roc: {
    fpr: number[];
    tpr: number[];
    thresholds: Array<number | null>;
    auc: number;
  };
  errors: Array<{
    partition: string;
    sample_index: number;
    true_label: number;
    nearest_label: number;
    confidence?: number;
    minimum_distance?: number;
    accepted: boolean;
    error_type: string;
  }>;
}
