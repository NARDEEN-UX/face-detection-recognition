import json

import numpy as np
import pytest

from app.config import PCA_ARTIFACT_PATH, PHASE2_DATASET_PATH
from app.core.pca_artifact import rebuild_phase3_artifact


def test_rebuild_phase3_artifact_projects_all_splits_consistently(tmp_path):
    rng = np.random.default_rng(7)
    train = rng.normal(size=(8, 6)).astype(np.float32)
    known_test = rng.normal(size=(4, 6)).astype(np.float32)
    unknown = np.empty((0, 6), dtype=np.float32)
    source_path = tmp_path / "phase2.npz"
    output_path = tmp_path / "phase3.npz"
    np.savez_compressed(
        source_path,
        X_train=train,
        y_train=np.array([1, 1, 2, 2, 3, 3, 4, 4]),
        X_test=known_test,
        y_test=np.array([1, 2, 3, 4]),
        X_unk=unknown,
        y_unk=np.array([], dtype=np.int64),
        height=2,
        width=3,
        prep=json.dumps({"norm": "zscore"}),
        split=json.dumps({"seed": 7}),
    )

    summary = rebuild_phase3_artifact(source_path, output_path, component_count=3)
    with np.load(output_path, allow_pickle=False) as artifact:
        mean = artifact["mean"]
        components = artifact["components"]
        assert artifact["P_train"].shape == (8, 3)
        assert artifact["P_test"].shape == (4, 3)
        assert artifact["P_unk"].shape == (0, 3)
        np.testing.assert_allclose(artifact["P_train"], (train - mean) @ components.T)
        np.testing.assert_allclose(artifact["P_test"], (known_test - mean) @ components.T)
        np.testing.assert_allclose(artifact["P_unk"], (unknown - mean) @ components.T)
        assert artifact["phase2_sha256"].item() == summary["source_sha256"]
        assert artifact["prep"].item() == json.dumps({"norm": "zscore"})
    assert summary["components"] == 3


def test_saved_phase3_training_projections_match_phase2_features():
    phase2 = np.load(PHASE2_DATASET_PATH, allow_pickle=False)
    phase3 = np.load(PCA_ARTIFACT_PATH, allow_pickle=False)
    try:
        expected = (phase2["X_train"].astype(np.float64) - phase3["mean"]) @ phase3["components"].T
        np.testing.assert_allclose(phase3["P_train"], expected, rtol=1e-5, atol=1e-5)
        assert phase3["phase2_sha256"].item()
    finally:
        phase2.close()
        phase3.close()


@pytest.mark.parametrize("component_count", [0, -1])
def test_rebuild_rejects_non_positive_component_count(tmp_path, component_count):
    with pytest.raises(ValueError, match="must be positive"):
        rebuild_phase3_artifact(tmp_path / "missing.npz", tmp_path / "output.npz", component_count)
