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
from app.core.detector import center_inside, detect_haar_calibrated, iou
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


def test_calibrated_haar_detects_first_sample_in_color_and_grayscale():
    image = cv2.cvtColor(cv2.imread(str(FULL_IMAGE_DIR / "s01" / "01.jpg")), cv2.COLOR_BGR2RGB)
    gt = tuple(load_ground_truth().iloc[0][key] for key in ("x1", "y1", "x2", "y2"))
    color_box = detect_haar_calibrated(image)
    gray_box = detect_haar_calibrated(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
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

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    gray_response = client.post("/api/v1/phase1/detect", files={"file": ("face.png", encoded.tobytes(), "image/png")})
    assert gray_response.status_code == 200
    assert gray_response.json()["is_grayscale"] is True


@pytest.mark.parametrize("method", ["haar_calibrated", "haar_raw", "skin", "auto"])
def test_detect_endpoint_accepts_detection_method_enum_values(client, method):
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    response = client.post(
        f"/api/v1/phase1/detect?method={method}",
        files={"file": ("face.jpg", path.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200


def test_detect_endpoint_rejects_invalid_detection_method(client):
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    response = client.post(
        "/api/v1/phase1/detect?method=not_a_detector",
        files={"file": ("face.jpg", path.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 422


def test_detect_endpoint_supports_grayscale_debug_and_tuning(client):
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    response = client.post(
        "/api/v1/phase1/detect?method=skin&simulate_grayscale=true&include_debug=true"
        "&cr_min=133&cr_max=173&cb_min=77&cb_max=127&y_min=80",
        files={"file": ("face.jpg", path.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["is_grayscale"] is True
    assert body["skin_mask_base64"].startswith("data:image/png;base64,")
    assert body["cleaned_mask_base64"].startswith("data:image/png;base64,")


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
