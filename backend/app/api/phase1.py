"""Phase 1 dataset, detection, and benchmark routes."""

from __future__ import annotations

import time

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.core.dataset import dataset_summary, get_sample, get_subject_samples
from app.core.detector import (
    detect_auto,
    encode_image_data_uri,
    evaluate_benchmark,
    iou,
    is_grayscale,
)
from app.core.image_io import decode_uploaded_image, read_image
from app.schemas import DetectionMethod, DetectionResponse, SampleResponse, SubjectResponse


router = APIRouter(prefix="/api/v1/phase1", tags=["phase1"])


def _box_response(box: tuple[int, int, int, int] | None) -> dict | None:
    if box is None:
        return None
    return {"x1": int(box[0]), "y1": int(box[1]), "x2": int(box[2]), "y2": int(box[3]),
            "width": int(box[2] - box[0]), "height": int(box[3] - box[1])}


def _decode_upload(contents: bytes) -> np.ndarray:
    try:
        return decode_uploaded_image(contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _detect(image: np.ndarray, method: DetectionMethod = DetectionMethod.auto):
    if method is not DetectionMethod.auto:
        raise HTTPException(status_code=422, detail="Only Auto Hybrid detection is supported")
    return detect_auto(image), DetectionMethod.auto.value, None


def _resize_width(image: np.ndarray, width: int) -> np.ndarray:
    if image.shape[1] <= width:
        return image
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


@router.get("/dataset/summary")
def get_dataset_summary():
    return dataset_summary()


@router.get("/dataset/sample/{subject}/{img_no}", response_model=SampleResponse)
def get_dataset_sample(
    subject: int,
    img_no: int,
    overlay: bool = Query(False),
    method: DetectionMethod = Query(DetectionMethod.auto),
):
    try:
        sample = get_sample(subject, img_no)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    image_bgr = read_image(sample["full_path"], cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=404, detail="Full image is not readable")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    crop_bgr = read_image(sample["crop_path"], cv2.IMREAD_COLOR)
    sample["image_base64"] = encode_image_data_uri(image_rgb, ".jpg")
    sample["official_crop_base64"] = (
        encode_image_data_uri(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), ".jpg")
        if crop_bgr is not None else None
    )
    sample["annotated_image_base64"] = None
    sample["detection"] = None
    if overlay:
        box, used_method, _ = _detect(image_rgb, method)
        annotated = image_rgb.copy()
        if box is not None:
            cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
        sample["annotated_image_base64"] = encode_image_data_uri(annotated, ".jpg")
        sample["detection"] = {"found": box is not None, "method_used": used_method, "box": _box_response(box)}
    return sample


@router.get("/dataset/subject/{subject}", response_model=SubjectResponse)
def get_dataset_subject(subject: int, overlay: bool = Query(False),
                        method: DetectionMethod = Query(DetectionMethod.auto),
                        thumbnail_width: int = Query(240, ge=120, le=640)):
    try:
        samples = get_subject_samples(subject)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    images = []
    for sample in samples:
        image_bgr = read_image(sample["full_path"], cv2.IMREAD_COLOR)
        crop_bgr = read_image(sample["crop_path"], cv2.IMREAD_COLOR)
        if image_bgr is None or crop_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        item = {
            "subject": sample["subject"], "img_no": sample["img_no"], "lab_no": sample["lab_no"],
            "gt_box": sample["gt_box"], "full_path": sample["full_path"], "crop_path": sample["crop_path"],
            "thumbnail_base64": encode_image_data_uri(_resize_width(image_rgb, thumbnail_width), ".jpg"),
            "official_crop_base64": encode_image_data_uri(crop_rgb, ".jpg"),
            "annotated_image_base64": None, "detection": None,
        }
        if overlay:
            box, used_method, _ = _detect(image_rgb, method)
            annotated = image_rgb.copy()
            gt = sample["gt_box"]
            cv2.rectangle(annotated, (gt["x1"], gt["y1"]), (gt["x2"], gt["y2"]), (0, 255, 0), 3)
            if box is not None:
                cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 3)
            item["annotated_image_base64"] = encode_image_data_uri(_resize_width(annotated, thumbnail_width), ".jpg")
            gt_box = (gt["x1"], gt["y1"], gt["x2"], gt["y2"])
            item["detection"] = {
                "found": box is not None, "method_used": used_method,
                "box": _box_response(box), "iou": iou(box, gt_box),
            }
        images.append(item)
    return {"subject": subject, "images": images}


@router.post("/detect", response_model=DetectionResponse)
async def detect_uploaded_image(
    file: UploadFile = File(...),
    method: DetectionMethod = Query(DetectionMethod.auto),
    simulate_grayscale: bool = Query(False),
):
    contents = await file.read()
    image = _decode_upload(contents)
    if simulate_grayscale and image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = is_grayscale(image)
    started = time.perf_counter()
    box, method_used, _ = _detect(image, method)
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
