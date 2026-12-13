import numpy as np

from app.config import FULL_IMAGE_DIR, PREP
from app.core.preprocess import (
    get_detection_dataframe,
    hist_equalize,
    load_phase2_dataset,
    make_split,
    preprocess_stages,
)


def test_hist_equalize_and_preprocess_stages():
    gray = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    equalized = hist_equalize(gray)
    assert equalized.dtype == np.uint8
    assert equalized.shape == gray.shape
    equalized, final = preprocess_stages(gray, he="clahe", mask=True, norm="scale01")
    assert equalized.dtype == np.uint8
    assert final.dtype == np.float32
    assert final.shape == gray.shape
    assert 0.0 <= float(final.min()) <= float(final.max()) <= 1.0


def test_detection_dataframe_has_expected_gt_fallback_count():
    frame = get_detection_dataframe()
    assert len(frame) == 750
    assert int(frame["found"].sum()) == 727
    assert int(frame["used_gt"].sum()) == 23


def test_make_split_is_disjoint_and_reproducible():
    subjects = np.repeat(np.arange(1, 51), 15)
    role = make_split(subjects, n_unknown=10, n_train=10, seed=0, mode="random")
    assert (role == "train").sum() == 400
    assert (role == "test").sum() == 200
    assert (role == "unknown").sum() == 150
    assert set(subjects[role == "test"]) <= set(subjects[role == "train"])
    assert set(subjects[role == "unknown"]).isdisjoint(set(subjects[role == "train"]))
    assert np.array_equal(role, make_split(subjects, n_unknown=10, n_train=10, seed=0, mode="random"))


def test_saved_phase2_dataset_shape_and_metadata():
    data = load_phase2_dataset()
    assert data.X_train.shape == (400, 6144)
    assert data.X_test.shape == (200, 6144)
    assert data.X_unk.shape == (150, 6144)
    assert data.width == 64 and data.height == 96
    assert data.prep == PREP


def test_phase2_endpoints(client):
    summary = client.get("/api/v1/phase2/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["counts"] == {"train": 400, "known_test": 200, "unknown_test": 150}
    assert body["train_mean_face"].startswith("data:image/png;base64,")

    preview = client.post("/api/v1/phase2/preview", json={"subject": 1, "img_no": 1})
    assert preview.status_code == 200
    preview_body = preview.json()
    assert preview_body["stats"]["vector_length"] == 6144
    assert preview_body["final_preprocessed"].startswith("data:image/png;base64,")

    split = client.post("/api/v1/phase2/split-preview", json={"n_unknown": 10, "n_train": 10, "seed": 0, "mode": "random"})
    assert split.status_code == 200
    assert len(split.json()["role_matrix"]) == 50
    assert len(split.json()["role_matrix"][0]) == 15

    comparison = client.get("/api/v1/phase2/compare-options")
    assert comparison.status_code == 200
    assert len(comparison.json()["table"]) == 12
    assert len(comparison.json()["samples"]) == 3


def test_phase2_uploaded_preview(client):
    path = FULL_IMAGE_DIR / "s01" / "01.jpg"
    response = client.post("/api/v1/phase2/preview", files={"file": ("face.jpg", path.read_bytes(), "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["source"]["found"] is True
