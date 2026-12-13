"""Phase 1 face detectors and dataset evaluation."""

from __future__ import annotations

import base64
import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy import ndimage as ndi

from app.config import (
    BENCHMARK_CACHE_PATH,
    HAAR_EQUALIZE,
    HAAR_HEIGHT_STRETCH,
    HAAR_MIN_NEIGHBORS,
    HAAR_MIN_SIZE,
    HAAR_SCALE_FACTOR,
    HAAR_VERTICAL_SHIFT,
    HAAR_WIDTH_SCALE,
    MIN_IOU,
    SKIN_PARAMS,
)
from app.core.dataset import load_ground_truth
from app.core.image_io import read_image


Box = tuple[int, int, int, int]

# Keep the lightweight API predictable in server/test processes.  Haar itself
# remains unchanged; this only avoids OpenCV creating a large worker pool per
# request on machines where the default thread count is very high.
cv2.setNumThreads(1)


def _load_haar_cascade() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    storage = cv2.FileStorage(
        cascade_path.read_text(encoding="utf-8"),
        cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
    )
    if not storage.isOpened():
        raise RuntimeError("OpenCV frontal-face Haar cascade could not be loaded")
    try:
        cascade = cv2.CascadeClassifier()
        cascade.read(storage.getFirstTopLevelNode())
    finally:
        storage.release()
    if cascade.empty():
        raise RuntimeError("OpenCV frontal-face Haar cascade could not be loaded")
    return cascade


_HAAR = _load_haar_cascade()


def is_grayscale(img: np.ndarray, tol: int = 2) -> bool:
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        return True
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError("Expected a 2D grayscale or 3-channel image")
    r, g, b = [img[..., index].astype(np.int16) for index in range(3)]
    return bool(np.abs(r - g).max() <= tol and np.abs(g - b).max() <= tol)


def _as_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.ndim == 3 and img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    return img


def rgb_to_ycrcb(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = _as_rgb(img)
    r, g, b = [rgb[..., index].astype(np.float32) for index in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = 128 + 0.713 * (r - y)
    cb = 128 + 0.564 * (b - y)
    return y, cr, cb


def skin_mask(img: np.ndarray, cr_min: float, cr_max: float, cb_min: float, cb_max: float, y_min: float) -> np.ndarray:
    y, cr, cb = rgb_to_ycrcb(img)
    return (cr >= cr_min) & (cr <= cr_max) & (cb >= cb_min) & (cb <= cb_max) & (y >= y_min)


def clean_mask(mask: np.ndarray, open_k: int, close_k: int, fill_holes: bool) -> np.ndarray:
    result = mask
    if open_k > 1:
        result = ndi.binary_opening(result, structure=np.ones((open_k, open_k)))
    if close_k > 1:
        result = ndi.binary_closing(result, structure=np.ones((close_k, close_k)))
    if fill_holes:
        result = ndi.binary_fill_holes(result)
    return result


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """8-connected component labeling by BFS, matching the notebook implementation."""

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    components: list[dict[str, Any]] = []
    next_label = 1
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for y0, x0 in np.argwhere(mask):
        if labels[y0, x0]:
            continue
        queue = deque([(int(y0), int(x0))])
        labels[y0, x0] = next_label
        count = sum_x = sum_y = 0
        ymin = ymax = int(y0)
        xmin = xmax = int(x0)
        while queue:
            y, x = queue.popleft()
            count += 1
            sum_x += x
            sum_y += y
            ymin, ymax = min(ymin, y), max(ymax, y)
            xmin, xmax = min(xmin, x), max(xmax, x)
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = next_label
                    queue.append((ny, nx))
        components.append({"id": next_label, "area": count, "box": (xmin, ymin, xmax, ymax),
                           "cx": sum_x / count, "cy": sum_y / count})
        next_label += 1
    return labels, components


def detect_skin(img: np.ndarray, return_debug: bool = False, **params: Any) -> Any:
    options = {**SKIN_PARAMS, **params}
    height_full, width_full = img.shape[:2]
    scale = float(options["scale"])
    small = cv2.resize(_as_rgb(img), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = small.shape[:2]
    raw = skin_mask(small, options["cr_min"], options["cr_max"], options["cb_min"], options["cb_max"], options["y_min"])
    clean = clean_mask(raw, options["open_k"], options["close_k"], options["fill_holes"])
    labels, components = connected_components(clean)
    best = None
    best_score = -1.0
    candidates = []
    for component in components:
        x1, y1, x2, y2 = component["box"]
        box_width, box_height = x2 - x1 + 1, y2 - y1 + 1
        fraction = component["area"] / (height * width)
        aspect_ratio = box_height / box_width
        fill_ratio = component["area"] / (box_width * box_height)
        if not (options["min_area"] <= fraction <= options["max_area"] and
                options["ar_min"] <= aspect_ratio <= options["ar_max"] and fill_ratio >= options["min_fill"]):
            continue
        dx = abs(component["cx"] - width / 2) / (width / 2)
        score = component["area"] * np.exp(-options["center_w"] * dx)
        candidates.append(component)
        if score > best_score:
            best, best_score = component, float(score)

    box = None
    if best is not None:
        x1, y1, x2, y2 = best["box"]
        convert = lambda value: int(round(value / scale))
        box = (max(0, convert(x1)), max(0, convert(y1)), min(width_full, convert(x2 + 1)), min(height_full, convert(y2 + 1)))
    if return_debug:
        return box, {"small": small, "raw": raw, "clean": clean, "labels": labels,
                     "comps": components, "cands": candidates, "best": best}
    return box


def _gray(img: np.ndarray, equalize: bool = True) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(_as_rgb(img), cv2.COLOR_RGB2GRAY)
    return cv2.equalizeHist(gray) if equalize else gray


def _detect_haar_raw_with_rects(img: np.ndarray, return_all: bool = False, *,
                                scale_factor: float = HAAR_SCALE_FACTOR,
                                min_neighbors: int = HAAR_MIN_NEIGHBORS,
                                min_size: int = HAAR_MIN_SIZE,
                                equalize: bool = HAAR_EQUALIZE) -> Any:
    gray = _gray(img, equalize=equalize)
    rects = _HAAR.detectMultiScale(gray, scaleFactor=scale_factor,
                                   minNeighbors=min_neighbors, minSize=(min_size, min_size))
    if len(rects) == 0:
        return (None, rects) if return_all else None
    x, y, width, height = max(rects, key=lambda rect: int(rect[2]) * int(rect[3]))
    box = (int(x), int(y), int(x + width), int(y + height))
    return (box, rects) if return_all else box


def detect_haar_raw(img: np.ndarray, return_all: bool = False, *,
                    scale_factor: float = HAAR_SCALE_FACTOR,
                    min_neighbors: int = HAAR_MIN_NEIGHBORS,
                    min_size: int = HAAR_MIN_SIZE,
                    equalize: bool = HAAR_EQUALIZE) -> Any:
    """Return the largest equalized Haar rectangle without calibration."""

    return _detect_haar_raw_with_rects(
        img, return_all=return_all, scale_factor=scale_factor,
        min_neighbors=min_neighbors, min_size=min_size, equalize=equalize,
    )


def detect_haar(img: np.ndarray, calibrated: bool = False, return_all: bool = False) -> Any:
    """Compatibility wrapper for the notebook's generic Haar detector."""

    return detect_haar_calibrated(img, return_all=return_all) if calibrated else detect_haar_raw(img, return_all=return_all)


def adjust_box(box: Box, width_scale: float = HAAR_WIDTH_SCALE, height_stretch: float = HAAR_HEIGHT_STRETCH,
               vertical_shift: float = HAAR_VERTICAL_SHIFT, image_width: int | None = None,
               image_height: int | None = None) -> Box:
    height = image_height if image_height is not None else 480
    width = image_width if image_width is not None else 640
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2 + vertical_shift * (box[3] - box[1])
    box_width = (box[2] - box[0]) * width_scale
    box_height = (box[3] - box[1]) * height_stretch
    return (int(max(0, cx - box_width / 2)), int(max(0, cy - box_height / 2)),
            int(min(width, cx + box_width / 2)), int(min(height, cy + box_height / 2)))


def detect_haar_calibrated(img: np.ndarray, return_all: bool = False, *,
                           scale_factor: float = HAAR_SCALE_FACTOR,
                           min_neighbors: int = HAAR_MIN_NEIGHBORS,
                           min_size: int = HAAR_MIN_SIZE,
                           equalize: bool = HAAR_EQUALIZE,
                           width_scale: float = HAAR_WIDTH_SCALE,
                           height_stretch: float = HAAR_HEIGHT_STRETCH,
                           vertical_shift: float = HAAR_VERTICAL_SHIFT) -> Any:
    result = _detect_haar_raw_with_rects(
        img, return_all=return_all, scale_factor=scale_factor,
        min_neighbors=min_neighbors, min_size=min_size, equalize=equalize,
    )
    if return_all:
        raw, rects = result
        calibrated = None if raw is None else adjust_box(
            raw, width_scale, height_stretch, vertical_shift,
            image_width=img.shape[1], image_height=img.shape[0],
        )
        return calibrated, rects
    return None if result is None else adjust_box(
        result, width_scale, height_stretch, vertical_shift,
        image_width=img.shape[1], image_height=img.shape[0],
    )


def detect_auto(img: np.ndarray, skin_fallback: bool = True, return_method: bool = False,
                return_debug: bool = False, *,
                skin_params: dict[str, Any] | None = None,
                haar_params: dict[str, Any] | None = None) -> Any:
    """Use calibrated Haar first, with optional skin fallback for color images."""

    skin_params = skin_params or {}
    haar_params = haar_params or {}
    debug = None
    skin_box = None
    if return_debug:
        # Debug mode exposes the segmentation path even when Auto succeeds
        # with Haar, so the UI can explain both branches of the hybrid.
        skin_box, debug = detect_skin(img, return_debug=True, **skin_params)
    if is_grayscale(img):
        box = detect_haar_calibrated(img, **haar_params)
        method = "haar_calibrated"
    else:
        box = detect_haar_calibrated(img, **haar_params)
        method = "haar_calibrated"
        if box is None and skin_fallback:
            box = skin_box if return_debug else detect_skin(img, **skin_params)
            method = "skin_fallback"
    if return_method and return_debug:
        return box, method, debug
    if return_method:
        return box, method
    if return_debug:
        return box, debug
    return box


def iou(box_a: Box | None, box_b: Box | None) -> float:
    if box_a is None or box_b is None:
        return 0.0
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = ((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]) +
             (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]) - intersection)
    return float(intersection / union) if union > 0 else 0.0


def center_inside(pred_box: Box | None, gt_box: Box) -> bool:
    return bool(pred_box is not None and gt_box[0] <= (pred_box[0] + pred_box[2]) / 2 <= gt_box[2]
                and gt_box[1] <= (pred_box[1] + pred_box[3]) / 2 <= gt_box[3])


def _metric_row(name: str, boxes: list[Box | None], ious: list[float], centers: list[bool], times: list[float]) -> dict[str, Any]:
    return {
        "method": name,
        "found %": 100.0 * sum(box is not None for box in boxes) / len(boxes),
        "correct (IoU>=0.5) %": 100.0 * sum(value >= 0.5 for value in ious) / len(ious),
        "center inside GT %": 100.0 * sum(centers) / len(centers),
        "mean IoU": float(np.mean(ious)),
        "ms / image": float(np.mean(times)),
    }


def evaluate_benchmark(force: bool = False) -> dict[str, Any]:
    """Evaluate and cache Auto Hybrid detection performance."""

    global _BENCHMARK_CACHE
    if not force and _BENCHMARK_CACHE is not None and _is_auto_benchmark(_BENCHMARK_CACHE):
        return _BENCHMARK_CACHE
    if not force and BENCHMARK_CACHE_PATH.exists():
        try:
            cached = json.loads(BENCHMARK_CACHE_PATH.read_text(encoding="utf-8"))
            if _is_auto_benchmark(cached):
                _BENCHMARK_CACHE = cached
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    frame = load_ground_truth()
    detector_specs: list[tuple[str, Callable[[np.ndarray], Box | None]]] = [
        ("Auto Hybrid", detect_auto),
    ]
    results: list[dict[str, Any]] = []
    failure_map: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in detector_specs}
    for name, detector in detector_specs:
        boxes: list[Box | None] = []
        ious: list[float] = []
        centers: list[bool] = []
        times: list[float] = []
        for _, row in frame.iterrows():
            image_bgr = read_image(row.full_path, cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Could not read {row.full_path}")
            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            gt = (int(row.x1), int(row.y1), int(row.x2), int(row.y2))
            started = time.perf_counter()
            box = detector(image)
            elapsed = (time.perf_counter() - started) * 1000
            value = iou(box, gt)
            boxes.append(box)
            ious.append(value)
            centers.append(center_inside(box, gt))
            times.append(elapsed)
            failure_map[name].append({"subject": int(row.subject), "img_no": int(row.img_no), "iou": value,
                                      "gt_box": list(gt), "pred_box": list(box) if box else None})
        results.append(_metric_row(name, boxes, ious, centers, times))

    failures = {name: sorted(items, key=lambda item: item["iou"])[:6] for name, items in failure_map.items()}
    payload = {"table": results, "worst_cases": failures, "min_iou": MIN_IOU}
    _BENCHMARK_CACHE = payload
    try:
        BENCHMARK_CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass
    return payload


def _is_auto_benchmark(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("table"), list)
        and len(payload["table"]) == 1
        and isinstance(payload["table"][0], dict)
        and payload["table"][0].get("method") == "Auto Hybrid"
    )


def generate_det_df(fallback_to_gt: bool = False, min_iou: float = MIN_IOU):
    """Build the notebook-style detection dataframe for the dataset pipeline.

    ``fallback_to_gt`` is intentionally an explicit dataset-only option. API
    upload handling never calls this function and therefore never substitutes
    a ground-truth box for a missing detection.
    """

    frame = load_ground_truth().reset_index(drop=True)
    rows = []
    for _, row in frame.iterrows():
        image_bgr = read_image(row.full_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read {row.full_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        gt = (int(row.x1), int(row.y1), int(row.x2), int(row.y2))
        box = detect_auto(image)
        score = iou(box, gt)
        found = box is not None and score >= min_iou
        used_gt = bool(not found and fallback_to_gt)
        selected = gt if used_gt else box
        rows.append({
            "subject": int(row.subject), "img_no": int(row.img_no),
            "full_path": row.full_path, "crop_path": row.crop_path,
            "found": bool(found), "used_gt": used_gt, "iou": float(score),
            "dx1": int(selected[0]) if selected else -1,
            "dy1": int(selected[1]) if selected else -1,
            "dx2": int(selected[2]) if selected else -1,
            "dy2": int(selected[3]) if selected else -1,
        })
    import pandas as pd
    return pd.DataFrame(rows)


evaluate_dataset = evaluate_benchmark


_BENCHMARK_CACHE: dict[str, Any] | None = None


def encode_image_data_uri(image: np.ndarray, extension: str = ".jpg") -> str:
    # Public callers pass RGB arrays; OpenCV's encoder expects BGR ordering.
    encodable = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 and image.shape[2] == 3 else image
    success, encoded = cv2.imencode(extension, encodable)
    if not success:
        raise ValueError("Could not encode image")
    mime = "image/png" if extension.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"
