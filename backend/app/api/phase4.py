"""Phase 4 Euclidean nearest-neighbor recognition routes."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.euclidean import calibrate_threshold, nearest_neighbors
from app.core.recognition_data import (
    UNKNOWN_SPLIT_SEED,
    RecognitionData,
    load_recognition_data,
)


router = APIRouter(prefix="/api/v1/phase4", tags=["phase4"])


class ProjectionRequest(BaseModel):
    projection: list[float]
    threshold: float | None = None


def _get_data() -> RecognitionData:
    try:
        return load_recognition_data()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Recognition data unavailable: {exc}") from exc


@router.get("/summary")
def get_summary() -> dict:
    data = _get_data()
    calibration = calibrate_threshold(data)
    return {
        "method": "euclidean_1nn",
        "feature_count": data.component_count,
        "training_samples": int(data.train.shape[0]),
        "known_test_samples": int(data.known_test.shape[0]),
        "unknown_samples": int(data.unknown.shape[0]),
        "known_identities": sorted(int(value) for value in np.unique(data.train_labels)),
        "unknown_identities": sorted(int(value) for value in np.unique(data.unknown_labels)),
        "unknown_calibration_identities": list(data.unknown_calibration_labels),
        "unknown_evaluation_identities": list(data.unknown_evaluation_labels),
        "unknown_split_seed": UNKNOWN_SPLIT_SEED,
        "default_threshold": calibration.threshold,
    }


@router.get("/threshold-options")
def get_threshold_options() -> dict:
    data = _get_data()
    calibration = calibrate_threshold(data)
    return {
        "default_threshold": calibration.threshold,
        "objective": "youden_j",
        "youden_j": calibration.youden_j,
        "known_true_accept_rate": calibration.known_true_accept_rate,
        "unknown_false_accept_rate": calibration.unknown_false_accept_rate,
        "candidates": [
            {"threshold": float(threshold), "youden_j": float(score)}
            for threshold, score in zip(
                calibration.candidate_thresholds, calibration.candidate_youden_j
            )
        ],
    }


@router.post("/predict")
def predict(request: ProjectionRequest) -> dict:
    data = _get_data()
    if request.threshold is not None and (
        not np.isfinite(request.threshold) or request.threshold < 0
    ):
        raise HTTPException(status_code=422, detail="Threshold must be finite and non-negative")
    projection = np.asarray(request.projection, dtype=np.float64)
    if projection.ndim != 1 or projection.shape[0] != data.component_count:
        raise HTTPException(
            status_code=422,
            detail=f"Projection must contain exactly {data.component_count} values",
        )
    if not np.isfinite(projection).all():
        raise HTTPException(status_code=422, detail="Projection values must be finite")

    calibration = calibrate_threshold(data)
    threshold = calibration.threshold if request.threshold is None else request.threshold
    result = nearest_neighbors(data.train, data.train_labels, projection.reshape(1, -1))
    distance = float(result.distances[0])
    accepted = distance <= threshold
    return {
        "predicted_label": int(result.labels[0]) if accepted else None,
        "nearest_label": int(result.labels[0]),
        "minimum_distance": distance,
        "known": accepted,
        "threshold": float(threshold),
        "reference_index": int(result.indices[0]),
    }


@router.get("/evaluation")
def get_known_evaluation() -> dict:
    """Report closed-set 1-NN accuracy on the held-out known identities."""

    data = _get_data()
    result = nearest_neighbors(data.train, data.train_labels, data.known_test)
    correct = result.labels == data.known_test_labels
    return {
        "method": "euclidean_1nn",
        "samples": int(correct.size),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "labels": [int(value) for value in data.known_test_labels],
        "predictions": [int(value) for value in result.labels],
        "distances": [float(value) for value in result.distances],
    }
