"""Phase 1 dataset, detection, and benchmark routes."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.core.dataset import dataset_summary, get_sample, get_subject_samples
from app.core.detector import (
    detect_auto,
    detect_haar_calibrated,
    detect_haar_raw,
    detect_skin,
    encode_image_data_uri,
    evaluate_benchmark,
    iou,
    is_grayscale,
)
from app.schemas import DetectionMethod, DetectionResponse, SampleResponse, SubjectResponse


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


def _detect(image: np.ndarray, method: DetectionMethod, *, include_debug: bool = False,
            skin_params: dict[str, Any] | None = None,
            haar_params: dict[str, Any] | None = None):
    skin_params = skin_params or {}
    haar_params = haar_params or {}
    raw_haar_params = {key: value for key, value in haar_params.items()
                       if key in {"scale_factor", "min_neighbors", "min_size", "equalize"}}
    if method == DetectionMethod.haar_calibrated:
        return detect_haar_calibrated(image, **haar_params), method.value, None
    if method == DetectionMethod.haar_raw:
        return detect_haar_raw(image, **raw_haar_params), method.value, None
    if method == DetectionMethod.skin:
        if include_debug:
            box, debug = detect_skin(image, return_debug=True, **skin_params)
            return box, method.value, debug
        return detect_skin(image, **skin_params), method.value, None
    if method == DetectionMethod.auto:
        result = detect_auto(
            image, return_method=True, return_debug=include_debug,
            skin_params=skin_params, haar_params=haar_params,
        )
        if include_debug:
            return result
        box, used_method = result
        return box, used_method, None
    raise HTTPException(status_code=400, detail="Unsupported detection method")


def _tuning_params(cr_min: int | None, cr_max: int | None, cb_min: int | None,
                   cb_max: int | None, y_min: int | None, scale_factor: float | None,
                   min_neighbors: int | None, ws: float | None, hs: float | None,
                   dy: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
    skin_params = {
        key: value for key, value in {
            "cr_min": cr_min, "cr_max": cr_max, "cb_min": cb_min,
            "cb_max": cb_max, "y_min": y_min,
        }.items() if value is not None
    }
    haar_params = {
        key: value for key, value in {
            "scale_factor": scale_factor, "min_neighbors": min_neighbors,
            "width_scale": ws, "height_stretch": hs, "vertical_shift": dy,
        }.items() if value is not None
    }
    return skin_params, haar_params


def _mask_data_uri(mask: np.ndarray | None) -> str | None:
    if mask is None:
        return None
    return encode_image_data_uri((mask.astype(np.uint8) * 255), ".png")


def _resize_width(image: np.ndarray, width: int) -> np.ndarray:
    if image.shape[1] <= width:
        return image
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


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
    crop_bgr = cv2.imread(sample["crop_path"], cv2.IMREAD_COLOR)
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
                        method: DetectionMethod = Query(DetectionMethod.haar_calibrated),
                        thumbnail_width: int = Query(240, ge=120, le=640)):
    try:
        samples = get_subject_samples(subject)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    images = []
    for sample in samples:
        image_bgr = cv2.imread(sample["full_path"], cv2.IMREAD_COLOR)
        crop_bgr = cv2.imread(sample["crop_path"], cv2.IMREAD_COLOR)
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
    method: DetectionMethod = Query(DetectionMethod.haar_calibrated),
    simulate_grayscale: bool = Query(False),
    include_debug: bool = Query(False),
    cr_min: int | None = Query(None, ge=0, le=255),
    cr_max: int | None = Query(None, ge=0, le=255),
    cb_min: int | None = Query(None, ge=0, le=255),
    cb_max: int | None = Query(None, ge=0, le=255),
    y_min: int | None = Query(None, ge=0, le=255),
    scale_factor: float | None = Query(None, gt=1.0, le=2.0),
    min_neighbors: int | None = Query(None, ge=1, le=20),
    ws: float | None = Query(None, gt=0.1, le=2.0),
    hs: float | None = Query(None, gt=0.1, le=3.0),
    dy: float | None = Query(None, ge=-1.0, le=1.0),
):
    contents = await file.read()
    image = _decode_upload(contents)
    if simulate_grayscale and image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = is_grayscale(image)
    skin_params, haar_params = _tuning_params(
        cr_min, cr_max, cb_min, cb_max, y_min, scale_factor,
        min_neighbors, ws, hs, dy,
    )
    started = time.perf_counter()
    box, method_used, debug = _detect(
        image, method, include_debug=include_debug,
        skin_params=skin_params, haar_params=haar_params,
    )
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
        "skin_mask_base64": _mask_data_uri(debug.get("raw") if debug else None),
        "cleaned_mask_base64": _mask_data_uri(debug.get("clean") if debug else None),
    }


@router.get("/benchmark")
def get_benchmark(force: bool = Query(False)):
    return evaluate_benchmark(force=force)
