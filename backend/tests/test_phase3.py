import base64
import cv2
import numpy as np

from app.config import PHASE3_NPZ_PATH
from app.core.pca import PCAFromScratch, get_k_analysis, get_pca_state, verify_against_svd


def test_pca_matches_svd_on_small_matrix():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(12, 7))
    pca = PCAFromScratch().fit(X)
    check = verify_against_svd(pca, X)
    assert check["components_kept"] == 7
    assert check["min_abs_cosine_top20"] > 1 - 1e-5
    assert check["orthonormality_error"] < 1e-4
    assert check["max_full_reconstruction_error"] < 1e-5


def test_phase3_saved_training_shape_and_k_best():
    state = get_pca_state()
    assert state.data.X_train.shape == (528, 6144)
    assert len(state.pca.components_) == 526
    analysis = get_k_analysis()
    assert analysis["suggested_k"]["k_best"] == 50
    with np.load(PHASE3_NPZ_PATH, allow_pickle=False) as saved:
        assert int(saved["K"]) == 207
        assert saved["P_train"].shape == (528, 207)
        assert saved["components"].shape == (207, 6144)
        assert saved["mean"].shape == (6144,)
        assert np.all(saved["eigenvalues"] > 0)
        assert np.allclose(state.pca.transform(state.data.X_train)[:, :207], saved["P_train"], atol=1e-5)


def test_phase3_endpoints(client):
    summary = client.get("/api/v1/phase3/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["n_train"] == 528
    assert body["pixel_dim"] == 6144
    assert body["total_eigenfaces"] == 526
    assert body["k_final"] == 207
    assert body["mean_face"].startswith("data:image/png;base64,")

    faces = client.get("/api/v1/phase3/eigenfaces?page=0&page_size=2")
    assert faces.status_code == 200
    assert len(faces.json()["faces"]) == 2
    assert faces.json()["faces"][0]["index"] == 1
    encoded = faces.json()["faces"][0]["image"].split(",", 1)[1]
    eigenface = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert eigenface is not None
    assert float(eigenface.mean()) > 20
    assert float(eigenface.std()) > 20

    reconstruction = client.post("/api/v1/phase3/reconstruct", json={"dataset_split": "train", "index": 0, "k": 207, "skip": 0})
    assert reconstruction.status_code == 200
    reconstruction_body = reconstruction.json()
    assert reconstruction_body["mse"] >= 0
    assert reconstruction_body["original"].startswith("data:image/png;base64,")
    assert len(reconstruction_body["projection_coeffs"]) == 40

    analysis = client.get("/api/v1/phase3/k-analysis")
    assert analysis.status_code == 200
    assert analysis.json()["suggested_k"]["k_best"] == 50
