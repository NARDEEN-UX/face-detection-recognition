from pathlib import Path
import base64
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import CROP_IMAGE_DIR, FULL_IMAGE_DIR
from app.core.dataset import load_ground_truth
from app.core.detector import center_inside, detect_auto, iou
from app.core.image_io import read_image
from app.main import app




@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_label_mapping_has_all_images_and_exact_crop_sizes():
    frame = load_ground_truth()
    assert len(frame) == 750
    assert frame.subject.nunique() == 50
    assert frame.full_path.map(Path.exists).all()
    assert frame.crop_path.map(Path.exists).all()
    for row in frame.itertuples():
        with Image.open(row.crop_path) as crop:
            assert crop.size == (row.box_w, row.box_h)


def test_auto_hybrid_detects_first_sample_in_color_and_grayscale():
    image = cv2.cvtColor(read_image(FULL_IMAGE_DIR / "s01" / "01.jpg"), cv2.COLOR_BGR2RGB)
    gt = tuple(load_ground_truth().iloc[0][key] for key in ("x1", "y1", "x2", "y2"))
    color_box = detect_auto(image)
    gray_box = detect_auto(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    assert color_box is not None and iou(color_box, gt) >= 0.5
    assert gray_box is not None and iou(gray_box, gt) >= 0.5


def test_iou_and_center_metrics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou(None, (0, 0, 10, 10)) == 0.0
    assert center_inside((2, 2, 8, 8), (0, 0, 10, 10)) is True
    assert center_inside((20, 20, 30, 30), (0, 0, 10, 10)) is False


def test_health_and_dataset_summary(client):
    assert client.get("/health").status_code == 200
    summary = client.get("/api/v1/phase1/dataset/summary")
    assert summary.status_code == 200
    assert summary.json()["total_images"] == 750
    assert summary.json()["subjects"] == 50


def test_detect_endpoint_supports_color_and_grayscale_uploads(client):
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    color = path.read_bytes()
    color_response = client.post("/api/v1/phase1/detect", files={"file": ("face.jpg", color, "image/jpeg")})
    assert color_response.status_code == 200
    color_body = color_response.json()
    assert color_body["found"] is True
    assert color_body["box"] is not None
    assert color_body["cropped_face_base64"].startswith("data:image/png;base64,")

    image = read_image(path, cv2.IMREAD_GRAYSCALE)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    gray_response = client.post("/api/v1/phase1/detect", files={"file": ("face.png", encoded.tobytes(), "image/png")})
    assert gray_response.status_code == 200
    assert gray_response.json()["is_grayscale"] is True


def test_detect_endpoint_always_uses_auto_hybrid(client):
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    response = client.post(
        "/api/v1/phase1/detect",
        files={"file": ("face.jpg", path.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["method_used"] == "auto"


def test_phase1_detection_endpoints_do_not_expose_method_selection(client):
    schema = client.get("/openapi.json").json()
    detect_parameters = schema["paths"]["/api/v1/phase1/detect"]["post"].get("parameters", [])
    assert "method" not in {parameter["name"] for parameter in detect_parameters}
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    response = client.post(
        "/api/v1/phase1/detect?method=haar_raw",
        files={"file": ("face.jpg", path.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["method_used"] == "auto"


def test_detect_endpoint_supports_grayscale_with_auto_hybrid(client):
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    response = client.post(
        "/api/v1/phase1/detect?simulate_grayscale=true",
        files={"file": ("face.jpg", path.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["is_grayscale"] is True
    assert body["method_used"] == "auto"
    assert "skin_mask_base64" not in body


def test_subject_endpoint_returns_all_fifteen_samples(client):
    response = client.get("/api/v1/phase1/dataset/subject/1")
    assert response.status_code == 200
    body = response.json()
    assert body["subject"] == 1
    assert len(body["images"]) == 15
    assert body["images"][0]["thumbnail_base64"].startswith("data:image/jpeg;base64,")


def test_sample_endpoint_returns_ground_truth_and_official_crop(client):
    response = client.get("/api/v1/phase1/dataset/sample/6/5")
    assert response.status_code == 200
    body = response.json()
    assert body["gt_box"]["width"] > 0
    assert body["official_crop_base64"].startswith("data:image/jpeg;base64,")
