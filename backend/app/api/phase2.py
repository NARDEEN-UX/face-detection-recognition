"""Phase 2 preprocessing and train/test/unknown split routes."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.core.detector import detect_auto
from app.core.preprocess import (
    dataset_summary,
    load_phase2_dataset,
    preview_payload,
    sample_for_preview,
    split_preview,
)
from app.core.pipeline_artifacts import apply_split_configuration
from app.core.pipeline_artifacts import resolve_pipeline_artifacts
from app.schemas import Phase2PipelineApplyRequest


router = APIRouter(prefix="/api/v1/phase2", tags=["phase2"])


def _number(value: Any, cast: type[int] | type[float]) -> Any:
    return cast(value) if value not in (None, "") else None


def _prep_overrides(source: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ("margin", "width", "height", "he", "clip", "tile", "blur", "mask", "mask_scale", "norm"):
        if key not in source or source[key] in (None, ""):
            continue
        if key == "he" and str(source[key]).lower() != "none":
            raise HTTPException(status_code=422, detail="equalization is fixed to none")
        if key == "norm" and str(source[key]).lower() != "scale01":
            raise HTTPException(status_code=422, detail="normalization is fixed to scale01")
        if key in {"width", "height", "tile"}:
            result[key] = _number(source[key], int)
        elif key in {"margin", "clip", "blur", "mask_scale"}:
            result[key] = _number(source[key], float)
        elif key == "mask":
            enabled = source[key] if isinstance(source[key], bool) else str(source[key]).lower() in {"true", "1", "yes"}
            if not enabled:
                raise HTTPException(status_code=422, detail="the elliptical mask is always enabled")
            result[key] = True
        else:
            result[key] = str(source[key])
    return result


async def _preview_input(request: Request) -> tuple[dict[str, Any], Any | None]:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        return {key: value for key, value in form.items() if key != "file"}, form.get("file")
    try:
        return await request.json(), None
    except ValueError:
        return {}, None


def _decode_upload(contents: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a supported image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@router.get("/summary")
def get_phase2_summary(artifact_id: str | None = None):
    try:
        phase2_path, _ = resolve_pipeline_artifacts(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    data = load_phase2_dataset(phase2_path)
    values = dataset_summary(data)
    rng = np.random.default_rng(1)
    picks = rng.choice(len(data.X_train), min(8, len(data.X_train)), replace=False)
    from app.core.detector import encode_image_data_uri

    mean_face = data.X_train.mean(axis=0).reshape(data.height, data.width)
    mean_display = _display_float(mean_face)
    random_faces = [encode_image_data_uri(_display_float(data.X_train[index].reshape(data.height, data.width)), ".png") for index in picks]
    random_face_labels = [f"s{int(data.y_train[index]):02d}" for index in picks]
    return {"prep": data.prep, "split": data.split, **values,
            "train_mean_face": encode_image_data_uri(mean_display, ".png"),
            "random_faces": random_faces, "random_face_labels": random_face_labels}


@router.post("/preview")
async def phase2_preview(request: Request):
    source, upload = await _preview_input(request)
    artifact_id = str(source.get("artifact_id") or "") or None
    try:
        phase2_path, _ = resolve_pipeline_artifacts(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    dataset = await run_in_threadpool(load_phase2_dataset, phase2_path)
    subject = _number(source.get("subject"), int)
    img_no = _number(source.get("img_no"), int)
    overrides = _prep_overrides(source)
    prep = {**dataset.prep, **overrides} if overrides else dataset.prep
    if subject is not None or img_no is not None:
        if subject is None or img_no is None:
            raise HTTPException(status_code=422, detail="subject and img_no must be provided together")
        try:
            image, box, metadata = await run_in_threadpool(sample_for_preview, subject, img_no)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    elif upload is not None:
        contents = await upload.read()
        image = await run_in_threadpool(_decode_upload, contents)
        detected = await run_in_threadpool(detect_auto, image)
        if detected is None:
            raise HTTPException(status_code=400, detail="Auto Hybrid did not find a face in the uploaded image")
        box = detected
        metadata = {"found": True, "used_gt": False}
    else:
        raise HTTPException(status_code=422, detail="Provide subject/img_no or an uploaded file")
    return {**await run_in_threadpool(preview_payload, image, box, prep), "source": metadata}


@router.post("/split-preview")
async def get_split_preview(request: Request):
    try:
        body = await request.json()
    except ValueError:
        body = {}
    artifact_id = str(body.pop("artifact_id", "") or "") or None
    try:
        phase2_path, _ = resolve_pipeline_artifacts(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    dataset = load_phase2_dataset(phase2_path)
    return split_preview({**dataset.split, **body})


@router.post("/split/apply")
def apply_split(body: Phase2PipelineApplyRequest):
    try:
        return apply_split_configuration(
            body.split.model_dump(),
            body.prep.model_dump(),
            body.artifact_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"Could not save the updated dataset artifacts: {exc}") from exc


def _display_float(values: np.ndarray) -> np.ndarray:
    image = np.asarray(values, dtype=np.float32)
    minimum, maximum = float(image.min()), float(image.max())
    if minimum >= 0 and maximum <= 1:
        return np.round(image * 255).clip(0, 255).astype(np.uint8)
    if maximum <= minimum:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.round((image - minimum) / (maximum - minimum) * 255).clip(0, 255).astype(np.uint8)
