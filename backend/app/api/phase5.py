"""Phase 5 classifier training and saved-model routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.model_registry import (
    MODEL_DEFAULTS,
    MODEL_LABELS,
    delete_saved_model,
    list_saved_models,
    train_or_load_model,
)
from app.core.recognition_data import RecognitionData, load_recognition_data


router = APIRouter(prefix="/api/v1/phase5", tags=["phase5"])


class TrainRequest(BaseModel):
    model_type: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    force: bool = False


def _get_data() -> RecognitionData:
    try:
        return load_recognition_data()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Recognition data unavailable: {exc}") from exc


@router.get("/options")
def get_model_options() -> dict[str, Any]:
    return {
        "models": [
            {
                "model_type": model_type,
                "label": MODEL_LABELS[model_type],
                "default_parameters": parameters,
            }
            for model_type, parameters in MODEL_DEFAULTS.items()
        ],
        "threshold_objective": "youden_j",
        "threshold_range": [0.0, 1.0],
    }


@router.get("/models")
def get_saved_models() -> dict[str, Any]:
    try:
        return {"models": list_saved_models()}
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Saved models unavailable: {exc}") from exc


@router.delete("/models/{model_id}")
def remove_saved_model(model_id: str) -> dict[str, Any]:
    try:
        delete_saved_model(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"Could not delete saved model: {exc}") from exc
    return {"deleted": True, "model_id": model_id}


@router.post("/train")
def train_model(request: TrainRequest) -> dict[str, Any]:
    try:
        trained_model, reused = train_or_load_model(
            _get_data(),
            request.model_type,
            request.parameters,
            force=request.force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return trained_model.metadata(reused=reused)
