"""Phase 1 dataset, detection, and benchmark routes."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.core.dataset import dataset_summary, get_sample
from app.core.detector import (
    detect_auto,
    detect_haar_calibrated,
    detect_haar_raw,
    detect_skin,
    encode_image_data_uri,
    evaluate_benchmark,
    is_grayscale,
)
from app.schemas import DetectionMethod, DetectionResponse, SampleResponse


router = APIRouter(prefix="/api/v1/phase1", tags=["phase1"])


def _box_response(box: tuple[int, int, int, int] | None) -> dict | None:
    if box is None:
        return None
    return {"x1": int(box[0]), "y1": int(box[1]), "x2": int(box[2]), "y2": int(box[3]),
            "width": int(box[2] - box[0]), "height": int(box[3] - box[1])}


def _decode_upload(contents: bytes) -> np.ndarray:
    array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a supported image")
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def _detect(image: np.ndarray, method: DetectionMethod):
    if method == DetectionMethod.haar_calibrated:
        return detect_haar_calibrated(image), method.value
    if method == DetectionMethod.haar_raw:
        return detect_haar_raw(image), method.value
    if method == DetectionMethod.skin:
        return detect_skin(image), method.value
    if method == DetectionMethod.auto:
        return detect_auto(image, return_method=True)
    raise HTTPException(status_code=400, detail="Unsupported detection method")


@router.get("/dataset/summary")
def get_dataset_summary():
    return dataset_summary()


@router.get("/dataset/sample/{subject}/{img_no}", response_model=SampleResponse)
def get_dataset_sample(subject: int, img_no: int, overlay: bool = Query(False),
                       method: DetectionMethod = Query(DetectionMethod.haar_calibrated)):
    try:
        sample = get_sample(subject, img_no)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    image_bgr = cv2.imread(sample["full_path"], cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=404, detail="Full image is not readable")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    sample["image_base64"] = encode_image_data_uri(image_rgb, ".jpg")
    sample["annotated_image_base64"] = None
    sample["detection"] = None
    if overlay:
        box, used_method = _detect(image_rgb, method)
        annotated = image_rgb.copy()
        if box is not None:
            cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
        sample["annotated_image_base64"] = encode_image_data_uri(annotated, ".jpg")
        sample["detection"] = {"found": box is not None, "method_used": used_method, "box": _box_response(box)}
    return sample


@router.post("/detect", response_model=DetectionResponse)
async def detect_uploaded_image(
    file: UploadFile = File(...),
    method: DetectionMethod = Query(DetectionMethod.haar_calibrated),
):
    contents = await file.read()
    image = _decode_upload(contents)
    gray = is_grayscale(image)
    started = time.perf_counter()
    box, method_used = _detect(image, method)
    inference_ms = (time.perf_counter() - started) * 1000

    original_rgb = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    annotated = original_rgb.copy()
    cropped = None
    if box is not None:
        cropped = original_rgb[max(0, box[1]):max(0, box[3]), max(0, box[0]):max(0, box[2])]
        if cropped.size == 0:
            cropped = None
        cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 3)
    return {
        "found": box is not None,
        "method_used": method_used,
        "is_grayscale": gray,
        "inference_ms": float(inference_ms),
        "box": _box_response(box),
        "annotated_image_base64": encode_image_data_uri(annotated, ".png"),
        "cropped_face_base64": encode_image_data_uri(cropped, ".png") if cropped is not None else None,
    }


@router.get("/benchmark")
def get_benchmark(force: bool = Query(False)):
    return evaluate_benchmark(force=force)
