import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import phase6
from app.core.evaluation import (
    binary_metrics,
    build_confusion_matrix,
    evaluate_euclidean,
    multiclass_metrics,
    roc_curve_auc,
)
from app.core.recognition_data import RecognitionData


@pytest.fixture
def recognition_data():
    return RecognitionData(
        train=np.array([[0.0], [0.2], [10.0], [10.2]]),
        train_labels=np.array([1, 1, 2, 2]),
        known_test=np.array([[0.1], [10.1]]),
        known_test_labels=np.array([1, 2]),
        unknown=np.array([[100.0], [101.0]]),
        unknown_labels=np.array([3, 4]),
        unknown_calibration_labels=(3,),
        unknown_evaluation_labels=(4,),
        component_count=1,
    )


@pytest.fixture
def client(monkeypatch, recognition_data):
    monkeypatch.setattr(phase6, "load_recognition_data", lambda: recognition_data)
    phase6._cached_evaluation.cache_clear()
    app = FastAPI()
    app.include_router(phase6.router)
    return TestClient(app)


def test_multiclass_confusion_and_metrics():
    matrix = build_confusion_matrix(
        np.array([1, 1, 2, 2]),
        np.array([1, 2, 2, 2]),
        np.array([1, 2]),
    )
    assert matrix.tolist() == [[1, 1], [0, 2]]
    metrics = multiclass_metrics(matrix)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_recall"] == pytest.approx(0.75)


def test_binary_metrics_have_documented_known_unknown_orientation():
    metrics = binary_metrics(
        np.array([True, True, False, False]),
        np.array([True, False, True, False]),
    )
    assert metrics["labels"] == ["known", "unknown"]
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["false_accept_rate"] == pytest.approx(0.5)
    assert metrics["false_reject_rate"] == pytest.approx(0.5)


def test_perfect_and_reversed_roc_auc():
    actual = np.array([True, True, False, False])
    perfect = roc_curve_auc(actual, np.array([4.0, 3.0, 2.0, 1.0]))
    reversed_scores = roc_curve_auc(actual, np.array([1.0, 2.0, 3.0, 4.0]))
    assert perfect["auc"] == pytest.approx(1.0)
    assert reversed_scores["auc"] == pytest.approx(0.0)
    assert perfect["fpr"][0] == pytest.approx(0.0)
    assert perfect["tpr"][0] == pytest.approx(0.0)
    assert perfect["fpr"][-1] == pytest.approx(1.0)
    assert perfect["tpr"][-1] == pytest.approx(1.0)
    assert np.diff(perfect["fpr"]).min() >= 0
    assert perfect["thresholds"][0] is None
    assert perfect["thresholds"][-1] is None


def test_roc_requires_both_binary_classes():
    with pytest.raises(ValueError, match="at least one known and one unknown"):
        roc_curve_auc(np.array([True, True]), np.array([1.0, 0.0]))


def test_evaluation_separates_closed_and_open_set_metrics(recognition_data):
    result = evaluate_euclidean(recognition_data)
    assert result["closed_set"]["accuracy"] == pytest.approx(1.0)
    assert result["open_set"]["accuracy"] == pytest.approx(1.0)
    assert result["open_set"]["false_accept_rate"] == pytest.approx(0.0)
    assert result["open_set"]["false_reject_rate"] == pytest.approx(0.0)
    assert result["roc"]["auc"] == pytest.approx(1.0)
    assert result["sample_counts"]["unknown_evaluation"] == 1
    assert result["errors"] == []


def test_confusion_matrix_rejects_unexpected_predicted_label():
    with pytest.raises(ValueError, match="Predicted values"):
        build_confusion_matrix(np.array([1]), np.array([9]), np.array([1, 2]))


def test_phase6_api_routes_return_evaluation_payloads(client):
    summary = client.get("/api/v1/phase6/summary")
    assert summary.status_code == 200
    assert summary.json()["closed_set"]["accuracy"] == pytest.approx(1.0)
    assert summary.json()["auc"] == pytest.approx(1.0)

    roc = client.get("/api/v1/phase6/roc")
    assert roc.status_code == 200
    assert roc.json()["auc"] == pytest.approx(1.0)
    assert roc.json()["thresholds"][0] is None
    assert roc.json()["thresholds"][-1] is None

    confusion = client.get("/api/v1/phase6/confusion")
    assert confusion.status_code == 200
    assert sum(map(sum, confusion.json()["open_set"]["matrix"])) == 3

    errors = client.get("/api/v1/phase6/errors?limit=2")
    assert errors.status_code == 200
    assert errors.json()["total"] == 0
    assert errors.json()["items"] == []

    evaluated = client.post("/api/v1/phase6/evaluate", json={"threshold": 0.1})
    assert evaluated.status_code == 200
    assert evaluated.json()["threshold"] == pytest.approx(0.1)

    euclidean = client.post("/api/v1/phase6/evaluate", json={})
    assert euclidean.status_code == 200
    assert euclidean.json()["method"] == "euclidean_1nn"


def test_phase6_rejects_negative_or_non_finite_threshold(client):
    negative = client.post("/api/v1/phase6/evaluate", json={"threshold": -1})
    assert negative.status_code == 422

    overflow = client.post(
        "/api/v1/phase6/evaluate",
        content='{"threshold": 1e309}',
        headers={"content-type": "application/json"},
    )
    assert overflow.status_code == 422
    assert overflow.json()["detail"] == "Threshold must be finite and non-negative"


def test_phase6_routes_are_registered_on_main_application():
    from app.main import app

    route_paths = set(TestClient(app).get("/openapi.json").json()["paths"])
    assert {
        "/api/v1/phase6/summary",
        "/api/v1/phase6/roc",
        "/api/v1/phase6/confusion",
        "/api/v1/phase6/errors",
        "/api/v1/phase6/evaluate",
        "/api/v1/phase5/train",
    }.issubset(route_paths)
