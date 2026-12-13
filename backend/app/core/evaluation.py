"""Metrics and dataset evaluation for Euclidean open-set recognition."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.core.euclidean import calibrate_threshold, nearest_neighbors
from app.core.model_registry import TrainedModel, predict_classifier
from app.core.recognition_data import RecognitionData


IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def build_confusion_matrix(
    actual: IntArray,
    predicted: IntArray,
    labels: IntArray,
) -> IntArray:
    """Build a confusion matrix with rows as actual and columns as predicted."""

    actual = np.asarray(actual, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    if actual.ndim != 1 or predicted.shape != actual.shape:
        raise ValueError("Actual and predicted labels must be equal-length 1D arrays")
    if labels.ndim != 1 or labels.size == 0 or np.unique(labels).size != labels.size:
        raise ValueError("Confusion matrix labels must be a non-empty unique 1D array")
    label_indices = {int(label): index for index, label in enumerate(labels)}
    if not set(actual.tolist()).issubset(label_indices):
        raise ValueError("Actual values contain labels outside the confusion matrix")
    if not set(predicted.tolist()).issubset(label_indices):
        raise ValueError("Predicted values contain labels outside the confusion matrix")

    actual_indices = np.fromiter((label_indices[int(value)] for value in actual), dtype=np.int64)
    predicted_indices = np.fromiter((label_indices[int(value)] for value in predicted), dtype=np.int64)
    encoded = actual_indices * labels.size + predicted_indices
    return np.bincount(encoded, minlength=labels.size**2).reshape(labels.size, labels.size)


def multiclass_metrics(matrix: IntArray) -> dict[str, float]:
    """Return accuracy and macro precision, recall, and F1 from a confusion matrix."""

    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Multiclass confusion matrix must be a non-empty square matrix")
    if np.any(matrix < 0):
        raise ValueError("Confusion matrix counts cannot be negative")

    true_positive = np.diag(matrix).astype(np.float64)
    precision = np.divide(
        true_positive,
        matrix.sum(axis=0),
        out=np.zeros_like(true_positive),
        where=matrix.sum(axis=0) != 0,
    )
    recall = np.divide(
        true_positive,
        matrix.sum(axis=1),
        out=np.zeros_like(true_positive),
        where=matrix.sum(axis=1) != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    total = int(matrix.sum())
    return {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }


def binary_metrics(actual_known: NDArray[np.bool_], predicted_known: NDArray[np.bool_]) -> dict[str, Any]:
    """Calculate known/unknown metrics; known is the positive class."""

    actual_known = np.asarray(actual_known, dtype=np.bool_)
    predicted_known = np.asarray(predicted_known, dtype=np.bool_)
    if actual_known.ndim != 1 or predicted_known.shape != actual_known.shape:
        raise ValueError("Binary actual and predicted labels must be equal-length 1D arrays")

    matrix = build_confusion_matrix(
        actual_known.astype(np.int64),
        predicted_known.astype(np.int64),
        np.array([1, 0], dtype=np.int64),
    )
    true_positive = int(matrix[0, 0])
    false_negative = int(matrix[0, 1])
    false_positive = int(matrix[1, 0])
    true_negative = int(matrix[1, 1])
    total = int(matrix.sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "labels": ["known", "unknown"],
        "confusion_matrix": matrix.tolist(),
        "true_positive": true_positive,
        "false_negative": false_negative,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "accuracy": (true_positive + true_negative) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "false_accept_rate": false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0,
        "false_reject_rate": false_negative / (false_negative + true_positive)
        if false_negative + true_positive
        else 0.0,
    }


def roc_curve_auc(
    actual_known: NDArray[np.bool_],
    known_scores: FloatArray,
) -> dict[str, Any]:
    """Calculate ROC coordinates and trapezoidal AUC from known-positive scores."""

    actual_known = np.asarray(actual_known, dtype=np.bool_)
    known_scores = np.asarray(known_scores, dtype=np.float64)
    if actual_known.ndim != 1 or known_scores.shape != actual_known.shape:
        raise ValueError("ROC labels and scores must be equal-length 1D arrays")
    if not np.isfinite(known_scores).all():
        raise ValueError("ROC scores must be finite")
    positives = int(actual_known.sum())
    negatives = int(actual_known.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("ROC requires at least one known and one unknown sample")

    order = np.argsort(-known_scores, kind="stable")
    sorted_scores = known_scores[order]
    sorted_actual = actual_known[order]
    true_positives = np.cumsum(sorted_actual, dtype=np.int64)
    false_positives = np.cumsum(~sorted_actual, dtype=np.int64)
    group_ends = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )

    tp = np.r_[0, true_positives[group_ends], positives]
    fp = np.r_[0, false_positives[group_ends], negatives]
    tpr = tp / positives
    fpr = fp / negatives
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    thresholds = [
        None,
        *sorted_scores[group_ends].astype(float).tolist(),
        None,
    ]
    return {
        "fpr": fpr.astype(float).tolist(),
        "tpr": tpr.astype(float).tolist(),
        "thresholds": thresholds,
        "auc": auc,
    }


def evaluate_euclidean(data: RecognitionData, threshold: float | None = None) -> dict[str, Any]:
    """Evaluate the known and unknown test partitions using a fixed threshold."""

    if threshold is None:
        threshold = calibrate_threshold(data).threshold
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Evaluation threshold must be a finite non-negative value")

    known_predictions = nearest_neighbors(data.train, data.train_labels, data.known_test)
    unknown_mask = np.isin(data.unknown_labels, data.unknown_evaluation_labels)
    unknown_projections = data.unknown[unknown_mask]
    unknown_labels = data.unknown_labels[unknown_mask]
    if unknown_projections.shape[0] == 0:
        raise ValueError("The PCA artifact has no unknown samples in the evaluation partition")
    unknown_predictions = nearest_neighbors(data.train, data.train_labels, unknown_projections)

    class_labels = np.unique(data.train_labels)
    closed_matrix = build_confusion_matrix(
        data.known_test_labels,
        known_predictions.labels,
        class_labels,
    )

    actual_known = np.r_[
        np.ones(data.known_test.shape[0], dtype=np.bool_),
        np.zeros(unknown_projections.shape[0], dtype=np.bool_),
    ]
    predicted_known = np.r_[
        known_predictions.distances <= threshold,
        unknown_predictions.distances <= threshold,
    ]
    open_metrics = binary_metrics(actual_known, predicted_known)
    known_scores = -np.r_[known_predictions.distances, unknown_predictions.distances]
    roc = roc_curve_auc(actual_known, known_scores)

    errors = []
    for index, (actual, predicted, distance) in enumerate(
        zip(data.known_test_labels, known_predictions.labels, known_predictions.distances)
    ):
        accepted = bool(distance <= threshold)
        if not accepted or actual != predicted:
            errors.append({
                "partition": "known_test",
                "sample_index": index,
                "true_label": int(actual),
                "nearest_label": int(predicted),
                "minimum_distance": float(distance),
                "accepted": accepted,
                "error_type": "false_reject" if not accepted else "misclassified_known",
            })
    for index, (actual, predicted, distance) in enumerate(
        zip(unknown_labels, unknown_predictions.labels, unknown_predictions.distances)
    ):
        if distance <= threshold:
            source_index = int(np.flatnonzero(unknown_mask)[index])
            errors.append({
                "partition": "unknown_evaluation",
                "sample_index": source_index,
                "true_label": int(actual),
                "nearest_label": int(predicted),
                "minimum_distance": float(distance),
                "accepted": True,
                "error_type": "false_accept",
            })

    errors.sort(key=lambda item: (item["error_type"], item["minimum_distance"]))
    calibration = calibrate_threshold(data)
    return {
        "method": "euclidean_1nn",
        "threshold": float(threshold),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calibration": {
            "objective": "youden_j",
            "youden_j": calibration.youden_j,
            "known_true_accept_rate": calibration.known_true_accept_rate,
            "unknown_false_accept_rate": calibration.unknown_false_accept_rate,
            "unknown_calibration_identities": list(data.unknown_calibration_labels),
            "unknown_evaluation_identities": list(data.unknown_evaluation_labels),
        },
        "sample_counts": {
            "known_test": int(data.known_test.shape[0]),
            "unknown_calibration": int(np.count_nonzero(
                np.isin(data.unknown_labels, data.unknown_calibration_labels)
            )),
            "unknown_evaluation": int(unknown_projections.shape[0]),
        },
        "closed_set": {
            **multiclass_metrics(closed_matrix),
            "labels": [int(value) for value in class_labels],
            "confusion_matrix": closed_matrix.tolist(),
            "correct": int(np.count_nonzero(known_predictions.labels == data.known_test_labels)),
            "samples": int(data.known_test.shape[0]),
        },
        "open_set": open_metrics,
        "roc": roc,
        "errors": errors,
    }


def evaluate_classifier(
    data: RecognitionData,
    trained_model: TrainedModel,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate one saved classifier on the held-out known and unknown partitions."""

    selected_threshold = trained_model.threshold if threshold is None else threshold
    if not np.isfinite(selected_threshold) or not 0 <= selected_threshold <= 1:
        raise ValueError("Classifier threshold must be a finite value between 0 and 1")

    known_predictions, known_scores = predict_classifier(trained_model, data.known_test)
    unknown_mask = np.isin(data.unknown_labels, data.unknown_evaluation_labels)
    unknown_projections = data.unknown[unknown_mask]
    unknown_labels = data.unknown_labels[unknown_mask]
    if unknown_projections.shape[0] == 0:
        raise ValueError("The PCA artifact has no unknown samples in the evaluation partition")
    unknown_predictions, unknown_scores = predict_classifier(trained_model, unknown_projections)

    class_labels = np.unique(data.train_labels)
    closed_matrix = build_confusion_matrix(
        data.known_test_labels,
        known_predictions,
        class_labels,
    )
    actual_known = np.r_[
        np.ones(data.known_test.shape[0], dtype=np.bool_),
        np.zeros(unknown_projections.shape[0], dtype=np.bool_),
    ]
    predicted_known = np.r_[
        known_scores >= selected_threshold,
        unknown_scores >= selected_threshold,
    ]
    open_metrics = binary_metrics(actual_known, predicted_known)
    roc = roc_curve_auc(actual_known, np.r_[known_scores, unknown_scores])

    errors = []
    for index, (actual, predicted, score) in enumerate(
        zip(data.known_test_labels, known_predictions, known_scores)
    ):
        accepted = bool(score >= selected_threshold)
        if not accepted or actual != predicted:
            errors.append({
                "partition": "known_test",
                "sample_index": index,
                "true_label": int(actual),
                "nearest_label": int(predicted),
                "confidence": float(score),
                "accepted": accepted,
                "error_type": "false_reject" if not accepted else "misclassified_known",
            })
    for index, (actual, predicted, score) in enumerate(
        zip(unknown_labels, unknown_predictions, unknown_scores)
    ):
        if score >= selected_threshold:
            source_index = int(np.flatnonzero(unknown_mask)[index])
            errors.append({
                "partition": "unknown_evaluation",
                "sample_index": source_index,
                "true_label": int(actual),
                "nearest_label": int(predicted),
                "confidence": float(score),
                "accepted": True,
                "error_type": "false_accept",
            })

    errors.sort(key=lambda item: (item["error_type"], -item["confidence"]))
    return {
        "method": trained_model.model_type,
        "model_id": trained_model.model_id,
        "model_type": trained_model.model_type,
        "parameters": trained_model.parameters,
        "threshold": float(selected_threshold),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calibration": {
            "objective": "youden_j",
            **trained_model.calibration,
            "unknown_calibration_identities": list(data.unknown_calibration_labels),
            "unknown_evaluation_identities": list(data.unknown_evaluation_labels),
        },
        "sample_counts": {
            "known_test": int(data.known_test.shape[0]),
            "unknown_calibration": int(np.count_nonzero(
                np.isin(data.unknown_labels, data.unknown_calibration_labels)
            )),
            "unknown_evaluation": int(unknown_projections.shape[0]),
        },
        "closed_set": {
            **multiclass_metrics(closed_matrix),
            "labels": [int(value) for value in class_labels],
            "confusion_matrix": closed_matrix.tolist(),
            "correct": int(np.count_nonzero(known_predictions == data.known_test_labels)),
            "samples": int(data.known_test.shape[0]),
        },
        "open_set": open_metrics,
        "roc": roc,
        "errors": errors,
    }
