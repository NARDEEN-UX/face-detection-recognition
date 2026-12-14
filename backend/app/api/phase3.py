"""Phase 3 PCA/eigenface, reconstruction, and diagnostic routes."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.config import K_FINAL, SKIP_FINAL
from app.core.detector import detect_auto, encode_image_data_uri
from app.core.pipeline_artifacts import apply_pca_components, resolve_pipeline_artifacts
from app.core.pca import get_k_analysis, get_pca_state, phase3_summary
from app.core.preprocess import face_to_gray, load_phase2_dataset, preprocess_stages
from app.schemas import PCAComponentsRequest


router = APIRouter(prefix="/api/v1/phase3", tags=["phase3"])


def _display(values: np.ndarray) -> np.ndarray:
    image = np.asarray(values, dtype=np.float32)
    minimum, maximum = float(image.min()), float(image.max())
    if minimum >= 0 and maximum <= 1:
        return np.round(image * 255).clip(0, 255).astype(np.uint8)
    if maximum <= minimum:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.round((image - minimum) / (maximum - minimum) * 255).clip(0, 255).astype(np.uint8)


def _display_eigenface(values: np.ndarray) -> np.ndarray:
    image = np.asarray(values, dtype=np.float32)
    minimum, maximum = float(image.min()), float(image.max())
    if maximum <= minimum:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.round((image - minimum) / (maximum - minimum) * 255).clip(0, 255).astype(np.uint8)


@router.get("/summary")
def get_phase3_summary(artifact_id: str | None = None):
    try:
        resolve_pipeline_artifacts(artifact_id)
        state = get_pca_state(artifact_id)
        summary = phase3_summary(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {**summary, "mean_face": encode_image_data_uri(_display(state.pca.mean_.reshape(state.data.height, state.data.width)), ".png")}


@router.get("/eigenfaces")
def get_eigenfaces(page: int = 0, page_size: int = 16, artifact_id: str | None = None):
    if page < 0 or page_size < 1 or page_size > 64:
        raise HTTPException(status_code=422, detail="page must be non-negative and page_size must be between 1 and 64")
    try:
        state = get_pca_state(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    start, end = page * page_size, min((page + 1) * page_size, len(state.pca.components_))
    faces = [{"index": index + 1,
              "variance_pct": float(state.pca.explained_ratio_[index] * 100),
              "image": encode_image_data_uri(_display_eigenface(state.pca.components_[index].reshape(state.data.height, state.data.width)), ".png")}
             for index in range(start, end)]
    return {"page": page, "page_size": page_size, "total": len(state.pca.components_), "faces": faces}


def _upload_vector(contents: bytes, artifact_id: str | None = None) -> tuple[np.ndarray, int, int]:
    image_bgr = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a supported image")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    box = detect_auto(image)
    if box is None:
        raise HTTPException(status_code=400, detail="Auto Hybrid did not find a face in the uploaded image")
    try:
        phase2_path, _ = resolve_pipeline_artifacts(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    prep = load_phase2_dataset(phase2_path).prep
    gray = face_to_gray(image, box, prep["margin"], prep["width"], prep["height"])
    _, final = preprocess_stages(gray, **{key: prep[key] for key in ("he", "clip", "tile", "blur", "mask", "mask_scale", "norm")})
    return final.ravel().astype(np.float32), prep["height"], prep["width"]


async def _reconstruct_input(request: Request) -> tuple[dict[str, Any], Any | None]:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        values = {key: value for key, value in form.items() if key != "file"}
        return values, form.get("file")
    try:
        return await request.json(), None
    except ValueError:
        return {}, None


@router.post("/reconstruct")
async def reconstruct(request: Request):
    payload, upload = await _reconstruct_input(request)
    try:
        k = int(payload.get("k", K_FINAL))
        skip = int(payload.get("skip", SKIP_FINAL))
        index = int(payload.get("index", 0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="index, k, and skip must be integers") from exc
    artifact_id = str(payload.get("artifact_id") or "") or None
    try:
        state = get_pca_state(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if upload is not None:
        x, height, width = await run_in_threadpool(_upload_vector, await upload.read(), artifact_id)
        split_name = "upload"
    else:
        split_name = str(payload.get("dataset_split", "train"))
        arrays = {"train": (state.data.X_train, state.data.y_train),
                  "known_test": (state.data.X_test, state.data.y_test),
                  "unknown": (state.data.X_unk, state.data.y_unk)}
        if split_name not in arrays:
            raise HTTPException(status_code=422, detail="dataset_split must be train, known_test, or unknown")
        values, labels = arrays[split_name]
        if index < 0 or index >= len(values):
            raise HTTPException(status_code=422, detail="index is outside the selected dataset split")
        x, height, width = values[index], state.data.height, state.data.width
    if not 1 <= k <= len(state.pca.components_) or not 0 <= skip < k:
        raise HTTPException(status_code=422, detail=f"k must be 1..{len(state.pca.components_)} and skip must be below k")
    return await run_in_threadpool(_render_reconstruction, state, x, height, width, k, skip, split_name, index)


def _render_reconstruction(state, x, height: int, width: int, k: int, skip: int, split_name: str, index: int) -> dict[str, Any]:
    coefficients = state.pca.transform(x[None, :])[0]
    selected = coefficients[skip:k]
    reconstruction = state.pca.mean_ + selected @ state.pca.components_[skip:k]
    error = np.abs(x.astype(np.float64) - reconstruction)
    return {
        "dataset_split": split_name, "index": index, "k": k, "skip": skip,
        "original": encode_image_data_uri(_display(x.reshape(height, width)), ".png"),
        "reconstruction": encode_image_data_uri(_display(reconstruction.reshape(height, width)), ".png"),
        "abs_error": encode_image_data_uri(_display(error.reshape(height, width)), ".png"),
        "mse": float(np.mean(error ** 2)),
        "variance_kept_pct": float(np.sum(state.pca.explained_ratio_[skip:k]) * 100),
        "projection_coeffs": coefficients[:40].tolist(),
    }


@router.get("/k-analysis")
def get_phase3_k_analysis(artifact_id: str | None = None):
    try:
        return get_k_analysis(artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/components")
def set_pca_components(request: PCAComponentsRequest):
    try:
        result = apply_pca_components(request.k, request.artifact_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"Could not save the updated PCA artifact: {exc}") from exc
    return {
        "artifact_id": str(result["artifact_id"]),
        "k": int(result["components"]),
        "training_samples": int(result["training_samples"]),
        "known_test_samples": int(result["known_test_samples"]),
        "unknown_samples": int(result["unknown_samples"]),
    }
