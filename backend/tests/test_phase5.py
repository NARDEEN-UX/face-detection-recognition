import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import phase4, phase5, phase6
from app.core.evaluation import evaluate_classifier
from app.core.model_registry import (
    MODEL_DEFAULTS,
    list_saved_models,
    load_saved_model,
    normalize_parameters,
    predict_classifier,
    train_or_load_model,
)
from app.core.recognition_data import RecognitionData


@pytest.fixture
def recognition_data():
    rng = np.random.default_rng(42)
    train = np.vstack([
        rng.normal(0.0, 0.2, size=(10, 4)),
        rng.normal(4.0, 0.2, size=(10, 4)),
    ])
    return RecognitionData(
        train=train,
        train_labels=np.array([1] * 10 + [2] * 10),
        known_test=np.array([[0.05, 0.02, -0.02, 0.01], [4.1, 3.9, 4.0, 4.0]]),
        known_test_labels=np.array([1, 2]),
        unknown=np.array([[20.0, 20.0, 20.0, 20.0], [-20.0, -20.0, -20.0, -20.0]]),
        unknown_labels=np.array([3, 4]),
        unknown_calibration_labels=(3,),
        unknown_evaluation_labels=(4,),
        component_count=4,
    )


@pytest.mark.parametrize("model_type", list(MODEL_DEFAULTS))
def test_each_supported_classifier_trains_and_is_reused(
    model_type,
    recognition_data,
    tmp_path,
):
    models_dir = tmp_path / "AI_models"
    trained, reused = train_or_load_model(
        recognition_data,
        model_type,
        models_dir=models_dir,
    )
    assert reused is False
    assert (models_dir / f"{trained.model_id}.joblib").is_file()
    assert (models_dir / f"{trained.model_id}.json").is_file()
    assert 0 <= trained.threshold <= 1

    loaded, reused = train_or_load_model(
        recognition_data,
        model_type,
        models_dir=models_dir,
    )
    assert reused is True
    assert loaded.model_id == trained.model_id
    assert load_saved_model(trained.model_id, recognition_data, models_dir).model_id == trained.model_id
    assert list_saved_models(models_dir)[0]["model_id"] == trained.model_id


def test_model_parameters_are_part_of_saved_model_identity(recognition_data, tmp_path):
    default_model, _ = train_or_load_model(
        recognition_data,
        "logistic_regression",
        models_dir=tmp_path,
    )
    configured_model, reused = train_or_load_model(
        recognition_data,
        "logistic_regression",
        {"C": 0.25},
        models_dir=tmp_path,
    )
    assert reused is False
    assert configured_model.model_id != default_model.model_id
    assert configured_model.parameters["C"] == pytest.approx(0.25)
    assert list_saved_models(tmp_path)[0]["model_id"] == configured_model.model_id


def test_model_identity_changes_when_training_data_changes(recognition_data, tmp_path):
    from dataclasses import replace

    original, _ = train_or_load_model(
        recognition_data,
        "logistic_regression",
        models_dir=tmp_path,
    )
    changed_data = replace(recognition_data, train=recognition_data.train + 0.01)
    changed, reused = train_or_load_model(
        changed_data,
        "logistic_regression",
        models_dir=tmp_path,
    )
    assert reused is False
    assert changed.model_id != original.model_id


def test_classifier_evaluation_and_prediction_use_calibrated_model(recognition_data, tmp_path):
    trained, _ = train_or_load_model(
        recognition_data,
        "logistic_regression",
        models_dir=tmp_path,
    )
    labels, scores = predict_classifier(trained, recognition_data.known_test)
    result = evaluate_classifier(recognition_data, trained)
    assert labels.tolist() == [1, 2]
    assert scores.shape == (2,)
    assert result["model_id"] == trained.model_id
    assert result["closed_set"]["accuracy"] == pytest.approx(1.0)
    assert result["sample_counts"]["unknown_evaluation"] == 1
    assert result["roc"]["fpr"][0] == 0.0
    assert result["roc"]["tpr"][-1] == 1.0


def test_model_configuration_validation_rejects_unknown_or_invalid_values():
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_parameters("not-a-model", {})
    with pytest.raises(ValueError, match="kernel"):
        normalize_parameters("svm", {"kernel": "unknown"})
    with pytest.raises(ValueError, match="positive"):
        normalize_parameters("logistic_regression", {"C": -1})
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_parameters("knn", {"not_a_parameter": 3})


def test_phase5_train_phase6_evaluate_and_phase4_predict_share_saved_model(
    monkeypatch,
    recognition_data,
    tmp_path,
):
    from app.core import model_registry

    monkeypatch.setattr(model_registry, "AI_MODELS_DIR", tmp_path / "AI_models")
    monkeypatch.setattr(phase5, "load_recognition_data", lambda: recognition_data)
    monkeypatch.setattr(phase6, "load_recognition_data", lambda: recognition_data)
    monkeypatch.setattr(phase4, "load_recognition_data", lambda: recognition_data)
    phase6._cached_classifier_evaluation.cache_clear()
    app = FastAPI()
    app.include_router(phase5.router)
    app.include_router(phase6.router)
    app.include_router(phase4.router)

    with TestClient(app) as client:
        trained = client.post(
            "/api/v1/phase5/train",
            json={"model_type": "logistic_regression", "parameters": {}},
        )
        assert trained.status_code == 200
        model = trained.json()
        assert model["reused"] is False

        reused = client.post(
            "/api/v1/phase5/train",
            json={"model_type": "logistic_regression", "parameters": {}},
        )
        assert reused.status_code == 200
        assert reused.json()["reused"] is True
        models = client.get("/api/v1/phase5/models")
        assert models.status_code == 200
        assert models.json()["models"][0]["model_id"] == model["model_id"]

        evaluation = client.post(
            "/api/v1/phase6/evaluate",
            json={"model_id": model["model_id"]},
        )
        assert evaluation.status_code == 200
        assert evaluation.json()["model_id"] == model["model_id"]

        prediction = client.post(
            "/api/v1/phase4/predict",
            json={
                "model_id": model["model_id"],
                "projection": recognition_data.train[0].tolist(),
            },
        )
        assert prediction.status_code == 200
        assert prediction.json()["model_id"] == model["model_id"]
        assert prediction.json()["score"] >= 0

        deleted = client.delete(f"/api/v1/phase5/models/{model['model_id']}")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": True, "model_id": model["model_id"]}
        assert client.get("/api/v1/phase5/models").json()["models"] == []
        assert client.delete(f"/api/v1/phase5/models/{model['model_id']}").status_code == 404
        assert client.post(
            "/api/v1/phase4/predict",
            json={
                "model_id": model["model_id"],
                "projection": recognition_data.train[0].tolist(),
            },
        ).status_code == 404

        invalid = client.post(
            "/api/v1/phase5/train",
            json={"model_type": "unknown", "parameters": {}},
        )
        assert invalid.status_code == 422
