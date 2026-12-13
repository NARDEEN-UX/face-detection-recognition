"""Train, calibrate, cache, and load Phase 5 classifiers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

import joblib
import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from app.config import AI_MODELS_DIR
from app.core.recognition_data import RecognitionData


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
PIPELINE_VERSION = "phase5-v1"
_MODEL_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_TRAINING_LOCK = RLock()

MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "svm": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "degree": 3},
    "logistic_regression": {"C": 1.0, "solver": "lbfgs", "max_iter": 1000},
    "knn": {"n_neighbors": 5, "weights": "distance", "metric": "minkowski", "p": 2},
    "lda": {"shrinkage": "auto"},
    "random_forest": {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
    },
    "extra_trees": {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
    },
}

MODEL_LABELS = {
    "svm": "Support Vector Machine",
    "logistic_regression": "Logistic Regression",
    "knn": "K-Nearest Neighbors",
    "lda": "Linear Discriminant Analysis",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
}


@dataclass(frozen=True)
class TrainedModel:
    model_id: str
    model_type: str
    parameters: dict[str, Any]
    estimator: Pipeline
    threshold: float
    calibration: dict[str, float]
    training_samples: int
    feature_count: int
    generated_at: str
    dataset_fingerprint: str

    def metadata(self, reused: bool = False) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_type": self.model_type,
            "model_label": MODEL_LABELS[self.model_type],
            "parameters": self.parameters,
            "threshold": self.threshold,
            "calibration": self.calibration,
            "training_samples": self.training_samples,
            "feature_count": self.feature_count,
            "generated_at": self.generated_at,
            "reused": reused,
        }


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"'{name}' must be a positive finite number")
    return result


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"'{name}' must be a positive integer")
    return value


def normalize_parameters(model_type: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Merge defaults and reject unsupported or invalid model settings."""

    if model_type not in MODEL_DEFAULTS:
        raise ValueError(f"Unsupported model type '{model_type}'")
    if not isinstance(parameters, dict):
        raise ValueError("Model parameters must be an object")

    normalized = {**MODEL_DEFAULTS[model_type], **parameters}
    unknown = set(parameters).difference(MODEL_DEFAULTS[model_type])
    if unknown:
        raise ValueError(f"Unsupported {model_type} parameter(s): {', '.join(sorted(unknown))}")

    if model_type == "svm":
        if not isinstance(normalized["kernel"], str) or normalized["kernel"] not in {
            "linear", "rbf", "poly", "sigmoid"
        }:
            raise ValueError("SVM kernel must be linear, rbf, poly, or sigmoid")
        normalized["C"] = _positive_number(normalized["C"], "C")
        gamma = normalized["gamma"]
        if isinstance(gamma, str):
            if gamma not in {"scale", "auto"}:
                raise ValueError("SVM gamma must be scale, auto, or a positive number")
        else:
            normalized["gamma"] = _positive_number(gamma, "gamma")
        normalized["degree"] = _positive_integer(normalized["degree"], "degree")
    elif model_type == "logistic_regression":
        normalized["C"] = _positive_number(normalized["C"], "C")
        if not isinstance(normalized["solver"], str) or normalized["solver"] not in {
            "lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"
        }:
            raise ValueError("Unsupported Logistic Regression solver")
        normalized["max_iter"] = _positive_integer(normalized["max_iter"], "max_iter")
    elif model_type == "knn":
        normalized["n_neighbors"] = _positive_integer(
            normalized["n_neighbors"], "n_neighbors"
        )
        if not isinstance(normalized["weights"], str) or normalized["weights"] not in {
            "uniform", "distance"
        }:
            raise ValueError("KNN weights must be uniform or distance")
        if not isinstance(normalized["metric"], str) or normalized["metric"] not in {
            "minkowski", "euclidean", "manhattan", "cosine"
        }:
            raise ValueError("Unsupported KNN distance metric")
        normalized["p"] = _positive_integer(normalized["p"], "p")
    elif model_type == "lda":
        shrinkage = normalized["shrinkage"]
        if shrinkage != "auto":
            if isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float)):
                raise ValueError("LDA shrinkage must be 'auto' or a number from 0 to 1")
            shrinkage = float(shrinkage)
            if not math.isfinite(shrinkage) or not 0 <= shrinkage <= 1:
                raise ValueError("LDA shrinkage must be 'auto' or a number from 0 to 1")
            normalized["shrinkage"] = shrinkage
    else:
        normalized["n_estimators"] = _positive_integer(
            normalized["n_estimators"], "n_estimators"
        )
        if normalized["n_estimators"] > 1000:
            raise ValueError("n_estimators cannot exceed 1000")
        if normalized["max_depth"] is not None:
            normalized["max_depth"] = _positive_integer(
                normalized["max_depth"], "max_depth"
            )
        normalized["min_samples_leaf"] = _positive_integer(
            normalized["min_samples_leaf"], "min_samples_leaf"
        )
        if normalized["max_features"] not in ("sqrt", "log2", None):
            raise ValueError("max_features must be sqrt, log2, or null")

    return normalized


def _make_estimator(model_type: str, parameters: dict[str, Any]) -> Pipeline:
    if model_type == "svm":
        estimator = CalibratedClassifierCV(
            estimator=SVC(random_state=42, **parameters),
            method="sigmoid",
            cv=3,
            ensemble=False,
        )
    elif model_type == "logistic_regression":
        estimator = LogisticRegression(random_state=42, **parameters)
    elif model_type == "knn":
        estimator = KNeighborsClassifier(**parameters)
    elif model_type == "lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", **parameters)
    elif model_type == "random_forest":
        estimator = RandomForestClassifier(random_state=42, n_jobs=1, **parameters)
    else:
        estimator = ExtraTreesClassifier(random_state=42, n_jobs=1, **parameters)
    scale_features = model_type in {"svm", "logistic_regression", "knn", "lda"}
    return Pipeline(
        [
            ("scaler", StandardScaler() if scale_features else "passthrough"),
            ("classifier", estimator),
        ]
    )


def _known_scores(estimator: Pipeline, features: FloatArray) -> FloatArray:
    probabilities = np.asarray(estimator.predict_proba(features), dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != features.shape[0]:
        raise ValueError("Classifier returned invalid known-face confidence scores")
    scores = probabilities.max(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Classifier returned non-finite known-face confidence scores")
    return scores


def predict_classifier(
    trained_model: TrainedModel,
    projections: FloatArray,
) -> tuple[IntArray, FloatArray]:
    """Return predicted identities and maximum class-probability scores."""

    values = np.asarray(projections, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != trained_model.feature_count:
        raise ValueError(
            f"Projections must be a 2D array with {trained_model.feature_count} features"
        )
    if not np.isfinite(values).all():
        raise ValueError("Projections must contain only finite values")
    labels = np.asarray(trained_model.estimator.predict(values), dtype=np.int64)
    return labels, _known_scores(trained_model.estimator, values)


def _fingerprint(data: RecognitionData) -> str:
    digest = hashlib.sha256()
    calibration_mask = np.isin(data.unknown_labels, data.unknown_calibration_labels)
    arrays = (
        data.train,
        data.train_labels,
        data.unknown[calibration_mask],
        data.unknown_labels[calibration_mask],
    )
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(json.dumps(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    digest.update(json.dumps(data.unknown_calibration_labels).encode("ascii"))
    return digest.hexdigest()


def _model_id(model_type: str, parameters: dict[str, Any], fingerprint: str) -> str:
    identity = {
        "model_type": model_type,
        "parameters": parameters,
        "dataset_fingerprint": fingerprint,
        "pipeline_version": PIPELINE_VERSION,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "python_version": platform.python_version(),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _calibrate_threshold(
    model: Pipeline,
    data: RecognitionData,
) -> dict[str, float]:
    class_counts = np.unique(data.train_labels, return_counts=True)[1]
    if class_counts.size < 2:
        raise ValueError("At least two known identities are required to train a classifier")
    folds = min(5, int(class_counts.min()))
    if folds < 2:
        raise ValueError("At least two training samples per identity are required for calibration")

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    known_oof_scores = np.empty(data.train.shape[0], dtype=np.float64)
    for train_indices, validation_indices in splitter.split(data.train, data.train_labels):
        fold_model = clone(model)
        fold_model.fit(data.train[train_indices], data.train_labels[train_indices])
        known_oof_scores[validation_indices] = _known_scores(
            fold_model,
            data.train[validation_indices],
        )

    unknown_mask = np.isin(data.unknown_labels, data.unknown_calibration_labels)
    unknown_calibration = data.unknown[unknown_mask]
    if unknown_calibration.shape[0] == 0:
        raise ValueError("No unknown samples are available for threshold calibration")
    model.fit(data.train, data.train_labels)
    unknown_scores = _known_scores(model, unknown_calibration)

    thresholds = np.unique(
        np.r_[0.0, known_oof_scores, unknown_scores, 1.0]
    )
    known_accept_rates = np.array([(known_oof_scores >= value).mean() for value in thresholds])
    unknown_false_accept_rates = np.array([(unknown_scores >= value).mean() for value in thresholds])
    youden_j = known_accept_rates - unknown_false_accept_rates
    best_index = int(np.argmax(youden_j))
    return {
        "threshold": float(thresholds[best_index]),
        "youden_j": float(youden_j[best_index]),
        "known_true_accept_rate": float(known_accept_rates[best_index]),
        "unknown_false_accept_rate": float(unknown_false_accept_rates[best_index]),
    }


def _model_path(model_id: str, models_dir: Path) -> Path:
    if not _MODEL_ID_PATTERN.fullmatch(model_id):
        raise ValueError("Model ID must be a 64-character hexadecimal identifier")
    return models_dir / f"{model_id}.joblib"


def _metadata_path(model_id: str, models_dir: Path) -> Path:
    if not _MODEL_ID_PATTERN.fullmatch(model_id):
        raise ValueError("Model ID must be a 64-character hexadecimal identifier")
    return models_dir / f"{model_id}.json"


def _unpack_model(path: Path, expected_id: str | None = None) -> TrainedModel:
    try:
        bundle = joblib.load(path)
    except (OSError, EOFError, ValueError, KeyError) as exc:
        raise ValueError(f"Could not load saved model at {path}: {exc}") from exc
    required_keys = {
        "format_version",
        "model_id",
        "model_type",
        "parameters",
        "estimator",
        "threshold",
        "calibration",
        "training_samples",
        "feature_count",
        "generated_at",
        "dataset_fingerprint",
    }
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError(f"Saved model at {path} is missing required metadata")
    if bundle["format_version"] != 1:
        raise ValueError(f"Saved model at {path} has an unsupported format")
    model_id = bundle.get("model_id")
    if not isinstance(model_id, str) or (expected_id is not None and model_id != expected_id):
        raise ValueError(f"Saved model at {path} has inconsistent model metadata")
    if bundle["model_type"] not in MODEL_DEFAULTS:
        raise ValueError(f"Saved model at {path} has an unsupported model type")
    estimator = bundle.get("estimator")
    if not isinstance(estimator, Pipeline):
        raise ValueError(f"Saved model at {path} does not contain a valid classifier pipeline")
    return TrainedModel(
        model_id=model_id,
        model_type=bundle["model_type"],
        parameters=bundle["parameters"],
        estimator=estimator,
        threshold=float(bundle["threshold"]),
        calibration=bundle["calibration"],
        training_samples=int(bundle["training_samples"]),
        feature_count=int(bundle["feature_count"]),
        generated_at=bundle["generated_at"],
        dataset_fingerprint=bundle["dataset_fingerprint"],
    )


def load_saved_model(
    model_id: str,
    data: RecognitionData,
    models_dir: Path | None = None,
) -> TrainedModel:
    """Load a persisted classifier and verify it matches the current data."""

    directory = AI_MODELS_DIR if models_dir is None else models_dir
    path = _model_path(model_id, directory)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model '{model_id}' was not found")
    trained_model = _unpack_model(path, model_id)
    expected_id = _model_id(
        trained_model.model_type,
        normalize_parameters(trained_model.model_type, trained_model.parameters),
        _fingerprint(data),
    )
    if expected_id != model_id or trained_model.dataset_fingerprint != _fingerprint(data):
        raise ValueError("Saved model does not match the current training/calibration data")
    return trained_model


def train_or_load_model(
    data: RecognitionData,
    model_type: str,
    parameters: dict[str, Any] | None = None,
    *,
    force: bool = False,
    models_dir: Path | None = None,
) -> tuple[TrainedModel, bool]:
    """Reuse an exact saved configuration or train and atomically persist it."""

    normalized = normalize_parameters(model_type, parameters or {})
    directory = AI_MODELS_DIR if models_dir is None else models_dir
    fingerprint = _fingerprint(data)
    model_id = _model_id(model_type, normalized, fingerprint)
    path = _model_path(model_id, directory)

    with _TRAINING_LOCK:
        if path.is_file() and not force:
            trained_model = _unpack_model(path, model_id)
            stored_id = _model_id(
                trained_model.model_type,
                normalize_parameters(trained_model.model_type, trained_model.parameters),
                fingerprint,
            )
            if (
                stored_id != model_id
                or trained_model.model_type != model_type
                or trained_model.parameters != normalized
                or trained_model.dataset_fingerprint != fingerprint
            ):
                raise ValueError("Saved model metadata does not match the requested configuration/data")
            return trained_model, True

        model = _make_estimator(model_type, normalized)
        if model_type == "knn":
            counts = np.unique(data.train_labels, return_counts=True)[1]
            folds = min(5, int(counts.min())) if counts.size else 0
            largest_validation_fold = math.ceil(data.train.shape[0] / folds) if folds else 0
            if normalized["n_neighbors"] > data.train.shape[0] - largest_validation_fold:
                raise ValueError("KNN n_neighbors is too large for the training folds")
        calibration = _calibrate_threshold(model, data)
        trained_model = TrainedModel(
            model_id=model_id,
            model_type=model_type,
            parameters=normalized,
            estimator=model,
            threshold=calibration["threshold"],
            calibration={
                key: value for key, value in calibration.items() if key != "threshold"
            },
            training_samples=int(data.train.shape[0]),
            feature_count=int(data.component_count),
            generated_at=datetime.now(timezone.utc).isoformat(),
            dataset_fingerprint=fingerprint,
        )

        directory.mkdir(parents=True, exist_ok=True)
        bundle = {
            "format_version": 1,
            "model_id": trained_model.model_id,
            "model_type": trained_model.model_type,
            "parameters": trained_model.parameters,
            "estimator": trained_model.estimator,
            "threshold": trained_model.threshold,
            "calibration": trained_model.calibration,
            "training_samples": trained_model.training_samples,
            "feature_count": trained_model.feature_count,
            "generated_at": trained_model.generated_at,
            "dataset_fingerprint": trained_model.dataset_fingerprint,
        }
        with tempfile.NamedTemporaryFile(
            prefix=f".{model_id}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        try:
            joblib.dump(bundle, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        metadata_path = _metadata_path(model_id, directory)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{model_id}.",
            suffix=".json.tmp",
            dir=directory,
            delete=False,
        ) as temporary_metadata:
            temporary_metadata_path = Path(temporary_metadata.name)
            json.dump(
                {
                    "format_version": 1,
                    **trained_model.metadata(),
                },
                temporary_metadata,
                sort_keys=True,
            )
        try:
            os.replace(temporary_metadata_path, metadata_path)
        finally:
            if temporary_metadata_path.exists():
                temporary_metadata_path.unlink()
        return trained_model, False


def list_saved_models(models_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return metadata for all persisted models without loading classifier code."""

    directory = AI_MODELS_DIR if models_dir is None else models_dir
    if not directory.exists():
        return []
    saved_models = []
    for metadata_path in sorted(directory.glob("*.json")):
        model_id = metadata_path.stem
        model_path = _model_path(model_id, directory)
        if not model_path.is_file():
            raise ValueError(f"Model metadata '{metadata_path.name}' has no matching artifact")
        try:
            with metadata_path.open(encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read model metadata at {metadata_path}: {exc}") from exc
        if (
            not isinstance(metadata, dict)
            or metadata.get("format_version") != 1
            or metadata.get("model_id") != model_id
            or metadata.get("model_type") not in MODEL_DEFAULTS
        ):
            raise ValueError(f"Model metadata at {metadata_path} is invalid")
        metadata["reused"] = True
        saved_models.append(metadata)
    saved_models.sort(key=lambda model: model["generated_at"], reverse=True)
    return saved_models


def delete_saved_model(model_id: str, models_dir: Path | None = None) -> None:
    """Remove a saved classifier and its metadata."""

    directory = AI_MODELS_DIR if models_dir is None else models_dir
    model_path = _model_path(model_id, directory)
    metadata_path = _metadata_path(model_id, directory)

    with _TRAINING_LOCK:
        if not model_path.exists() and not metadata_path.exists():
            raise FileNotFoundError(f"Saved model '{model_id}' was not found")
        if model_path.exists() and not model_path.is_file():
            raise ValueError(f"Saved model artifact '{model_path.name}' is not a file")
        if metadata_path.exists() and not metadata_path.is_file():
            raise ValueError(f"Saved model metadata '{metadata_path.name}' is not a file")

        if metadata_path.is_file():
            metadata_path.unlink()
        if model_path.is_file():
            model_path.unlink()
