import cv2
import pytest
from fastapi.testclient import TestClient

from app.api import phase4
from app.config import FULL_IMAGE_DIR, SPLIT
from app.core.preprocess import get_detection_dataframe, make_split
from app.core import model_registry
from app.core.image_io import read_image
from app.core.model_registry import train_or_load_model
from app.core.recognition_data import load_recognition_data
from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_image_recognition_projects_training_face_with_saved_preprocessing(client):
    frame = get_detection_dataframe()
    roles = make_split(frame.subject.to_numpy(), **SPLIT)
    training_sample = frame.loc[roles == "train"].iloc[0]
    image_path = FULL_IMAGE_DIR / f"s{int(training_sample.subject):02d}" / f"{int(training_sample.img_no):02d}.jpg"
    response = client.post(
        "/api/v1/phase4/recognize-image",
        files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True
    assert body["box"]["width"] > 0
    assert body["cropped_face_base64"].startswith("data:image/png;base64,")
    assert body["recognition"]["status"] == "accepted"
    assert body["recognition"]["predicted_label"] == int(training_sample.subject)
    assert body["recognition"]["minimum_distance"] == pytest.approx(0.0, abs=1e-8)
    expected_threshold = client.get("/api/v1/phase4/threshold-options").json()["default_threshold"]
    assert body["recognition"]["threshold"] == pytest.approx(expected_threshold)


def test_image_recognition_uses_the_selected_saved_classifier(client, monkeypatch, tmp_path):
    monkeypatch.setattr(model_registry, "AI_MODELS_DIR", tmp_path / "AI_models")
    trained_model, reused = train_or_load_model(
        load_recognition_data(),
        "logistic_regression",
    )
    assert reused is False
    image_path = FULL_IMAGE_DIR / "s03" / "03.jpg"

    response = client.post(
        f"/api/v1/phase4/recognize-image?model_id={trained_model.model_id}",
        files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["recognition"]["model_id"] == trained_model.model_id
    assert body["recognition"]["model_type"] == "logistic_regression"
    assert body["recognition"]["score"] is not None
    assert body["recognition"]["threshold"] == pytest.approx(trained_model.threshold)


def test_image_recognition_supports_grayscale_upload(client):
    image_path = FULL_IMAGE_DIR / "s03" / "03.jpg"
    gray = read_image(image_path, cv2.IMREAD_GRAYSCALE)
    success, encoded = cv2.imencode(".png", gray)
    assert success

    response = client.post(
        "/api/v1/phase4/recognize-image",
        files={"file": ("face.png", encoded.tobytes(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["found"] is True
    assert response.json()["recognition"]["status"] in {"accepted", "rejected"}


def test_image_recognition_uses_auto_hybrid_and_skips_model_when_no_face(client, monkeypatch):
    image_path = FULL_IMAGE_DIR / "s03" / "03.jpg"
    monkeypatch.setattr(phase4, "detect_auto", lambda image: None)
    monkeypatch.setattr(
        phase4,
        "load_pca_image_model",
        lambda: pytest.fail("A PCA model should not be loaded when no face is detected"),
    )

    response = client.post(
        "/api/v1/phase4/recognize-image",
        files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["found"] is False
    assert body["method_used"] == "auto"
    assert body["recognition"] == {
        "status": "no_face",
        "predicted_label": None,
        "nearest_label": None,
        "minimum_distance": None,
        "threshold": None,
        "known": None,
        "score": None,
        "model_id": None,
        "model_type": None,
    }


def test_image_recognition_rejects_invalid_image_upload(client):
    response = client.post(
        "/api/v1/phase4/recognize-image",
        files={"file": ("invalid.bin", b"not an image", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is not a supported image"


def test_image_recognition_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(phase4, "MAX_IMAGE_UPLOAD_BYTES", 4)
    response = client.post(
        "/api/v1/phase4/recognize-image",
        files={"file": ("large.jpg", b"12345", "image/jpeg")},
    )

    assert response.status_code == 413
