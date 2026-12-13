"""Phase 6 Euclidean evaluation and ROC routes."""

from __future__ import annotations

import math
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.core.evaluation import evaluate_euclidean
from app.core.euclidean import calibrate_threshold
from app.core.recognition_data import RecognitionData, load_recognition_data


router = APIRouter(prefix="/api/v1/phase6", tags=["phase6"])


class EvaluationRequest(BaseModel):
    threshold: float | None = None


def _get_data() -> RecognitionData:
    try:
        return load_recognition_data()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Recognition data unavailable: {exc}") from exc


@lru_cache(maxsize=16)
def _cached_evaluation(threshold: float) -> dict:
    try:
        return evaluate_euclidean(_get_data(), threshold)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"Evaluation unavailable: {exc}") from exc


def _default_threshold() -> float:
    data = _get_data()
    try:
        return calibrate_threshold(data).threshold
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"Threshold calibration unavailable: {exc}") from exc


def _get_evaluation(threshold: float | None, force: bool) -> dict:
    if force:
        _cached_evaluation.cache_clear()
    selected = _default_threshold() if threshold is None else threshold
    return _cached_evaluation(selected)


@router.get("/summary")
def get_summary(force: bool = Query(False)) -> dict:
    result = _get_evaluation(None, force)
    return {
        "method": result["method"],
        "generated_at": result["generated_at"],
        "threshold": result["threshold"],
        "sample_counts": result["sample_counts"],
        "closed_set": {
            key: result["closed_set"][key]
            for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "correct", "samples")
        },
        "open_set": {
            key: result["open_set"][key]
            for key in (
                "accuracy", "precision", "recall", "f1", "specificity",
                "false_accept_rate", "false_reject_rate",
            )
        },
        "auc": result["roc"]["auc"],
    }


@router.get("/roc")
def get_roc(force: bool = Query(False)) -> dict:
    result = _get_evaluation(None, force)
    return {"threshold": result["threshold"], **result["roc"]}


@router.get("/confusion")
def get_confusion(force: bool = Query(False)) -> dict:
    result = _get_evaluation(None, force)
    return {
        "closed_set": {
            "labels": result["closed_set"]["labels"],
            "matrix": result["closed_set"]["confusion_matrix"],
        },
        "open_set": {
            "labels": result["open_set"]["labels"],
            "matrix": result["open_set"]["confusion_matrix"],
        },
    }


@router.get("/errors")
def get_errors(
    limit: int = Query(50, ge=1, le=500),
    force: bool = Query(False),
) -> dict:
    result = _get_evaluation(None, force)
    return {"total": len(result["errors"]), "items": result["errors"][:limit]}


@router.post("/evaluate")
def post_evaluate(
    request: EvaluationRequest,
    force: bool = Query(False),
) -> dict:
    if request.threshold is not None and (
        not math.isfinite(request.threshold) or request.threshold < 0
    ):
        raise HTTPException(status_code=422, detail="Threshold must be finite and non-negative")
    return _get_evaluation(request.threshold, force)
