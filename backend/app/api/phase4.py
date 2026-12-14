"""Phase 4 Euclidean nearest-neighbor recognition routes."""

from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.detector import detect_auto, encode_image_data_uri
from app.core.euclidean import calibrate_threshold, nearest_neighbors
from app.core.image_io import decode_uploaded_image
from app.core.image_recognition import (
    PCAImageModel,
    load_pca_image_model,
    preprocess_detected_face,
    project_face,
)
from app.core.model_registry import (
    TrainedModel,
    load_saved_model,
    predict_classifier,
)
from app.core.recognition_data import (
    UNKNOWN_SPLIT_SEED,
    RecognitionData,
    load_recognition_data,
)
from app.schemas import ImageRecognitionResponse


router = APIRouter(prefix="/api/v1/phase4", tags=["phase4"])
MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024


class ProjectionRequest(BaseModel):
    projection: list[float]
    threshold: float | None = Field(default=None, ge=0)
    model_id: str | None = None


def _get_data() -> RecognitionData:
    try:
        return load_recognition_data()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Recognition data unavailable: {exc}") from exc


def _get_image_model() -> PCAImageModel:
    try:
        return load_pca_image_model()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Recognition model unavailable: {exc}") from exc


def _get_classifier(model_id: str, data: RecognitionData) -> TrainedModel:
    try:
        return load_saved_model(model_id, data)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=f"Saved model is unusable: {exc}") from exc


def _box_response(box: tuple[int, int, int, int]) -> dict[str, int]:
    x1, y1, x2, y2 = box
    return {
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "width": int(x2 - x1),
        "height": int(y2 - y1),
    }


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
    projection = np.asarray(request.projection, dtype=np.float64)
    if projection.ndim != 1 or projection.shape[0] != data.component_count:
        raise HTTPException(
            status_code=422,
            detail=f"Projection must contain exactly {data.component_count} values",
        )
    if not np.isfinite(projection).all():
        raise HTTPException(status_code=422, detail="Projection values must be finite")

    if request.model_id is not None:
        classifier = _get_classifier(request.model_id, data)
        threshold = classifier.threshold if request.threshold is None else request.threshold
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise HTTPException(
                status_code=422,
                detail="Classifier threshold must be a finite value between 0 and 1",
            )
        labels, scores = predict_classifier(classifier, projection.reshape(1, -1))
        accepted = bool(scores[0] >= threshold)
        return {
            "predicted_label": int(labels[0]) if accepted else None,
            "nearest_label": int(labels[0]),
            "minimum_distance": None,
            "score": float(scores[0]),
            "known": accepted,
            "threshold": float(threshold),
            "model_id": classifier.model_id,
            "model_type": classifier.model_type,
        }

    if request.threshold is not None and (
        not np.isfinite(request.threshold) or request.threshold < 0
    ):
        raise HTTPException(status_code=422, detail="Threshold must be finite and non-negative")
    calibration = calibrate_threshold(data)
    threshold = calibration.threshold if request.threshold is None else request.threshold
    result = nearest_neighbors(data.train, data.train_labels, projection.reshape(1, -1))
    distance = float(result.distances[0])
    accepted = distance <= threshold
    return {
        "predicted_label": int(result.labels[0]) if accepted else None,
        "nearest_label": int(result.labels[0]),
        "minimum_distance": distance,
        "score": None,
        "known": accepted,
        "threshold": float(threshold),
        "reference_index": int(result.indices[0]),
        "model_id": None,
        "model_type": "euclidean_1nn",
    }


@router.post("/recognize-image", response_model=ImageRecognitionResponse)
async def recognize_uploaded_image(
    file: UploadFile = File(...),
    threshold: float | None = Query(default=None, ge=0),
    model_id: str | None = Query(default=None),
) -> ImageRecognitionResponse:
    if threshold is not None and not np.isfinite(threshold):
        raise HTTPException(status_code=422, detail="Threshold must be finite and non-negative")

    try:
        contents = await file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(contents) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 10 MB limit")

    try:
        image = await run_in_threadpool(decode_uploaded_image, contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    started = time.perf_counter()
    box = await run_in_threadpool(detect_auto, image)
    if box is None:
        return ImageRecognitionResponse(
            found=False,
            method_used="auto",
            inference_ms=(time.perf_counter() - started) * 1000,
            box=None,
            cropped_face_base64=None,
            recognition={
                "status": "no_face",
                "predicted_label": None,
                "nearest_label": None,
                "minimum_distance": None,
                "threshold": None,
                "known": None,
            },
        )

    data = await run_in_threadpool(_get_data)
    classifier = await run_in_threadpool(_get_classifier, model_id, data) if model_id is not None else None
    if classifier is not None and threshold is not None and threshold > 1:
        raise HTTPException(
            status_code=422,
            detail="Classifier threshold must be a finite value between 0 and 1",
        )

    model = await run_in_threadpool(_get_image_model)
    if model.components.shape[0] != data.component_count:
        raise HTTPException(
            status_code=503,
            detail="PCA model component count does not match the recognition projections",
        )
    try:
        features = await run_in_threadpool(preprocess_detected_face, image, box, model.preprocessing)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Could not preprocess detected face: {exc}") from exc
    try:
        projection = await run_in_threadpool(project_face, features, model)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"Could not use saved recognition model: {exc}") from exc

    if classifier is None:
        try:
            calibration = await run_in_threadpool(calibrate_threshold, data)
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Could not calibrate recognition threshold: {exc}",
            ) from exc
        result = await run_in_threadpool(nearest_neighbors, data.train, data.train_labels, projection.reshape(1, -1))
        predicted_label = int(result.labels[0])
        distance = float(result.distances[0])
        score = None
        selected_threshold = calibration.threshold if threshold is None else float(threshold)
        accepted = distance <= selected_threshold
        selected_model_type = "euclidean_1nn"
        selected_model_id = None
    else:
        labels, scores = await run_in_threadpool(predict_classifier, classifier, projection.reshape(1, -1))
        predicted_label = int(labels[0])
        distance = None
        score = float(scores[0])
        selected_threshold = classifier.threshold if threshold is None else float(threshold)
        accepted = score >= selected_threshold
        selected_model_type = classifier.model_type
        selected_model_id = classifier.model_id
    x1, y1, x2, y2 = box
    cropped_face = image[y1:y2, x1:x2]
    return ImageRecognitionResponse(
        found=True,
        method_used="auto",
        inference_ms=(time.perf_counter() - started) * 1000,
        box=_box_response(box),
        cropped_face_base64=await run_in_threadpool(encode_image_data_uri, cropped_face, ".png"),
        recognition={
            "status": "accepted" if accepted else "rejected",
            "predicted_label": predicted_label if accepted else None,
            "nearest_label": predicted_label,
            "minimum_distance": distance,
            "threshold": selected_threshold,
            "known": accepted,
            "score": score,
            "model_id": selected_model_id,
            "model_type": selected_model_type,
        },
    )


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
