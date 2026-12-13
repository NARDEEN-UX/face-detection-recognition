"""Phase 6 evaluation and ROC routes for the selected recognition method."""

from __future__ import annotations

import math
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.core.evaluation import evaluate_classifier, evaluate_euclidean
from app.core.euclidean import calibrate_threshold
from app.core.model_registry import load_saved_model
from app.core.recognition_data import RecognitionData, load_recognition_data


router = APIRouter(prefix="/api/v1/phase6", tags=["phase6"])


class EvaluationRequest(BaseModel):
    threshold: float | None = None
    model_id: str | None = None


def clear_evaluation_cache() -> None:
    _cached_evaluation.cache_clear()
    _cached_classifier_evaluation.cache_clear()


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


@lru_cache(maxsize=32)
def _cached_classifier_evaluation(model_id: str, threshold: float) -> dict:
    data = _get_data()
    try:
        trained_model = load_saved_model(model_id, data)
        return evaluate_classifier(data, trained_model, threshold)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=f"Saved model is unusable: {exc}") from exc


def _get_selected_evaluation(
    threshold: float | None,
    force: bool,
    model_id: str | None,
) -> dict:
    if model_id is None:
        return _get_evaluation(threshold, force)
    if force:
        _cached_classifier_evaluation.cache_clear()
    data = _get_data()
    try:
        trained_model = load_saved_model(model_id, data)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=f"Saved model is unusable: {exc}") from exc
    selected_threshold = trained_model.threshold if threshold is None else threshold
    if not math.isfinite(selected_threshold) or not 0 <= selected_threshold <= 1:
        raise HTTPException(
            status_code=422,
            detail="Classifier threshold must be a finite value between 0 and 1",
        )
    return _cached_classifier_evaluation(model_id, selected_threshold)


@router.get("/summary")
def get_summary(
    force: bool = Query(False),
    model_id: str | None = Query(None),
) -> dict:
    result = _get_selected_evaluation(None, force, model_id)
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
def get_roc(
    force: bool = Query(False),
    model_id: str | None = Query(None),
) -> dict:
    result = _get_selected_evaluation(None, force, model_id)
    return {"threshold": result["threshold"], **result["roc"]}


@router.get("/confusion")
def get_confusion(
    force: bool = Query(False),
    model_id: str | None = Query(None),
) -> dict:
    result = _get_selected_evaluation(None, force, model_id)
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
    model_id: str | None = Query(None),
) -> dict:
    result = _get_selected_evaluation(None, force, model_id)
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
    return _get_selected_evaluation(request.threshold, force, request.model_id)
