import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import phase4
from app.config import PCA_ARTIFACT_PATH
from app.core.euclidean import calibrate_threshold, leave_one_out_distances, nearest_neighbors
from app.core.recognition_data import RecognitionData, load_recognition_data_from


@pytest.fixture
def recognition_data():
    return RecognitionData(
        train=np.array([[0.0, 0.0], [0.2, 0.0], [10.0, 10.0], [10.2, 10.0]]),
        train_labels=np.array([1, 1, 2, 2]),
        known_test=np.array([[0.1, 0.0], [10.1, 10.0]]),
        known_test_labels=np.array([1, 2]),
        unknown=np.array([[100.0, 100.0], [101.0, 100.0]]),
        unknown_labels=np.array([3, 4]),
        unknown_calibration_labels=(3,),
        unknown_evaluation_labels=(4,),
        component_count=2,
    )


@pytest.fixture
def client(monkeypatch, recognition_data):
    monkeypatch.setattr(phase4, "load_recognition_data", lambda: recognition_data)
    app = FastAPI()
    app.include_router(phase4.router)
    return TestClient(app)


def test_nearest_neighbors_returns_euclidean_distance_and_label():
    result = nearest_neighbors(
        np.array([[0.0, 0.0], [3.0, 4.0]]),
        np.array([7, 8]),
        np.array([[0.0, 0.0], [3.0, 3.0]]),
    )
    assert result.labels.tolist() == [7, 8]
    assert result.distances.tolist() == pytest.approx([0.0, 1.0])
    assert result.indices.tolist() == [0, 1]


def test_nearest_neighbors_rejects_incompatible_feature_dimensions():
    with pytest.raises(ValueError, match="features"):
        nearest_neighbors(np.ones((2, 3)), np.array([1, 1]), np.ones((1, 2)))


def test_leave_one_out_excludes_each_sample_itself():
    projections = np.array([[0.0], [0.25], [5.0], [5.25]])
    distances = leave_one_out_distances(projections, np.array([1, 1, 2, 2]))
    assert distances.tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_threshold_calibration_uses_known_loo_and_unknown_calibration_only(recognition_data):
    calibration = calibrate_threshold(recognition_data)
    assert calibration.threshold == pytest.approx(0.2)
    assert calibration.youden_j == pytest.approx(1.0)
    assert calibration.known_true_accept_rate == pytest.approx(1.0)
    assert calibration.unknown_false_accept_rate == pytest.approx(0.0)


def test_phase3_loader_validates_projection_dimensions(tmp_path):
    path = tmp_path / "phase3.npz"
    np.savez(
        path,
        P_train=np.ones((2, 2)),
        y_train=np.array([1, 1]),
        P_test=np.ones((1, 3)),
        y_test=np.array([1]),
        P_unk=np.ones((1, 2)),
        y_unk=np.array([2]),
    )
    with pytest.raises(ValueError, match="inconsistent feature dimensions"):
        load_recognition_data_from(path)


def test_repository_phase3_artifact_loads_and_splits_unknown_identities():
    data = load_recognition_data_from(PCA_ARTIFACT_PATH)
    assert data.train.shape == (528, 207)
    assert data.known_test.shape == (132, 207)
    assert data.unknown.shape == (90, 207)
    assert len(data.unknown_calibration_labels) == 3
    assert len(data.unknown_evaluation_labels) == 3
    assert not set(data.unknown_calibration_labels) & set(data.unknown_evaluation_labels)
    exact_match = nearest_neighbors(
        data.train,
        data.train_labels,
        data.train[:1],
    )
    assert exact_match.distances[0] == 0.0


def test_phase3_loader_rejects_unknown_identity_leakage(tmp_path):
    path = tmp_path / "phase3.npz"
    np.savez(
        path,
        P_train=np.ones((2, 2)),
        y_train=np.array([1, 1]),
        P_test=np.ones((1, 2)),
        y_test=np.array([1]),
        P_unk=np.ones((2, 2)),
        y_unk=np.array([1, 2]),
    )
    with pytest.raises(ValueError, match="overlap identities"):
        load_recognition_data_from(path)


def test_phase3_loader_rejects_non_integer_labels(tmp_path):
    path = tmp_path / "phase3.npz"
    np.savez(
        path,
        P_train=np.ones((2, 2)),
        y_train=np.array([1.5, 1.0]),
        P_test=np.ones((1, 2)),
        y_test=np.array([1]),
        P_unk=np.ones((2, 2)),
        y_unk=np.array([2, 3]),
    )
    with pytest.raises(ValueError, match="integer values"):
        load_recognition_data_from(path)


def test_predict_accepts_exact_projection_and_honors_threshold(client):
    response = client.post("/api/v1/phase4/predict", json={"projection": [0.0, 0.0]})
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_label"] == 1
    assert body["nearest_label"] == 1
    assert body["minimum_distance"] == pytest.approx(0.0)
    assert body["known"] is True

    rejected = client.post(
        "/api/v1/phase4/predict",
        json={"projection": [100.0, 100.0], "threshold": 0.1},
    )
    assert rejected.status_code == 200
    assert rejected.json()["predicted_label"] is None
    assert rejected.json()["known"] is False


def test_predict_rejects_wrong_projection_size(client):
    response = client.post("/api/v1/phase4/predict", json={"projection": [1.0]})
    assert response.status_code == 422


def test_predict_rejects_invalid_threshold(client):
    negative = client.post(
        "/api/v1/phase4/predict",
        json={"projection": [0.0, 0.0], "threshold": -1},
    )
    assert negative.status_code == 422

    overflow = client.post(
        "/api/v1/phase4/predict",
        content='{"projection":[0,0],"threshold":1e309}',
        headers={"content-type": "application/json"},
    )
    assert overflow.status_code == 422


def test_summary_and_known_evaluation_report_expected_data(client):
    summary = client.get("/api/v1/phase4/summary")
    assert summary.status_code == 200
    assert summary.json()["feature_count"] == 2
    assert summary.json()["training_samples"] == 4
    assert summary.json()["unknown_calibration_identities"] == [3]
    assert summary.json()["unknown_evaluation_identities"] == [4]

    evaluation = client.get("/api/v1/phase4/evaluation")
    assert evaluation.status_code == 200
    assert evaluation.json()["accuracy"] == pytest.approx(1.0)


def test_threshold_options_returns_calibration_sweep(client):
    response = client.get("/api/v1/phase4/threshold-options")
    assert response.status_code == 200
    body = response.json()
    assert body["objective"] == "youden_j"
    assert body["youden_j"] == pytest.approx(1.0)
    assert body["candidates"]


def test_phase4_routes_are_registered_on_main_application():
    from app.main import app

    route_paths = set(TestClient(app).get("/openapi.json").json()["paths"])
    assert {
        "/api/v1/phase4/summary",
        "/api/v1/phase4/threshold-options",
        "/api/v1/phase4/predict",
        "/api/v1/phase4/recognize-image",
        "/api/v1/phase4/evaluation",
        "/api/v1/phase5/options",
        "/api/v1/phase5/models",
        "/api/v1/phase5/train",
    }.issubset(route_paths)
