"""Euclidean nearest-neighbor classification and threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.core.recognition_data import RecognitionData


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class NearestNeighbors:
    labels: IntArray
    distances: FloatArray
    indices: IntArray


@dataclass(frozen=True)
class ThresholdCalibration:
    threshold: float
    youden_j: float
    known_true_accept_rate: float
    unknown_false_accept_rate: float
    candidate_thresholds: FloatArray
    candidate_youden_j: FloatArray


def nearest_neighbors(
    references: FloatArray,
    reference_labels: IntArray,
    queries: FloatArray,
) -> NearestNeighbors:
    """Return each query's nearest labeled reference and Euclidean distance."""

    references = np.asarray(references, dtype=np.float64)
    reference_labels = np.asarray(reference_labels, dtype=np.int64)
    queries = np.asarray(queries, dtype=np.float64)
    if references.ndim != 2 or queries.ndim != 2:
        raise ValueError("References and queries must be 2D arrays")
    if references.shape[0] == 0 or references.shape[1] == 0:
        raise ValueError("At least one non-empty reference vector is required")
    if reference_labels.shape != (references.shape[0],):
        raise ValueError("Reference labels must have one label per reference")
    if queries.shape[1] != references.shape[1]:
        raise ValueError(f"Queries must have {references.shape[1]} features")
    if not np.isfinite(references).all() or not np.isfinite(queries).all():
        raise ValueError("References and queries must contain only finite values")

    reference_norms = np.einsum("ij,ij->i", references, references)
    query_norms = np.einsum("ij,ij->i", queries, queries)
    squared_distances = query_norms[:, None] + reference_norms[None, :] - 2 * queries @ references.T
    np.maximum(squared_distances, 0, out=squared_distances)
    indices = np.argmin(squared_distances, axis=1)
    distances = np.linalg.norm(queries - references[indices], axis=1)
    return NearestNeighbors(
        labels=reference_labels[indices],
        distances=distances,
        indices=indices.astype(np.int64),
    )


def leave_one_out_distances(projections: FloatArray, labels: IntArray) -> FloatArray:
    """Get each training sample's nearest same/different reference excluding itself."""

    projections = np.asarray(projections, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if projections.ndim != 2 or labels.shape != (projections.shape[0],):
        raise ValueError("Training projections and labels have incompatible shapes")
    if projections.shape[0] < 2:
        raise ValueError("Leave-one-out distances require at least two samples")

    norms = np.einsum("ij,ij->i", projections, projections)
    squared_distances = norms[:, None] + norms[None, :] - 2 * projections @ projections.T
    np.maximum(squared_distances, 0, out=squared_distances)
    np.fill_diagonal(squared_distances, np.inf)
    nearest_indices = np.argmin(squared_distances, axis=1)
    return np.linalg.norm(projections - projections[nearest_indices], axis=1)


def calibrate_threshold(data: RecognitionData) -> ThresholdCalibration:
    """Choose a deterministic threshold using only calibration partitions."""

    known_distances = leave_one_out_distances(data.train, data.train_labels)
    unknown_mask = np.isin(data.unknown_labels, data.unknown_calibration_labels)
    unknown_calibration = data.unknown[unknown_mask]
    if unknown_calibration.shape[0] == 0:
        raise ValueError("The PCA artifact has no unknown samples for threshold calibration")
    unknown_distances = nearest_neighbors(data.train, data.train_labels, unknown_calibration).distances

    thresholds = np.unique(np.concatenate(([0.0], known_distances, unknown_distances)))
    known_accept_rates = np.array([(known_distances <= value).mean() for value in thresholds])
    unknown_false_accept_rates = np.array([(unknown_distances <= value).mean() for value in thresholds])
    youden_j = known_accept_rates - unknown_false_accept_rates
    best_index = int(np.argmax(youden_j))
    return ThresholdCalibration(
        threshold=float(thresholds[best_index]),
        youden_j=float(youden_j[best_index]),
        known_true_accept_rate=float(known_accept_rates[best_index]),
        unknown_false_accept_rate=float(unknown_false_accept_rates[best_index]),
        candidate_thresholds=thresholds,
        candidate_youden_j=youden_j,
    )
