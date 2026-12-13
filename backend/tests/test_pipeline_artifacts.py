import hashlib

import numpy as np

from app.core import pipeline_artifacts
from app.core.preprocess import Phase2Dataset


def test_split_update_saves_aligned_phase2_and_phase3_artifacts(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    split = {"n_unknown": 2, "n_train": 2, "seed": 3, "mode": "random"}
    candidate = Phase2Dataset(
        X_train=rng.normal(size=(6, 3)).astype(np.float32),
        y_train=np.array([1, 1, 2, 2, 3, 3]),
        X_test=rng.normal(size=(3, 3)).astype(np.float32),
        y_test=np.array([1, 2, 3]),
        X_unk=rng.normal(size=(2, 3)).astype(np.float32),
        y_unk=np.array([4, 4]),
        height=1,
        width=3,
        prep={"width": 3, "height": 1},
        split=split,
    )
    phase2_path = tmp_path / "phase2.npz"
    phase3_path = tmp_path / "phase3.npz"
    phase2_path.write_bytes(b"old-phase2")
    phase3_path.write_bytes(b"old-phase3")
    cache_clear = []

    monkeypatch.setattr(pipeline_artifacts, "_validate_workflow_split", lambda config: None)
    monkeypatch.setattr(pipeline_artifacts, "load_phase2_dataset", lambda: candidate)
    monkeypatch.setattr(pipeline_artifacts, "build_phase2_dataset", lambda prep, config: candidate)
    monkeypatch.setattr(pipeline_artifacts, "_saved_component_count", lambda path: 20)
    monkeypatch.setattr(pipeline_artifacts, "PHASE2_DATASET_PATH", phase2_path)
    monkeypatch.setattr(pipeline_artifacts, "PCA_ARTIFACT_PATH", phase3_path)
    monkeypatch.setattr(pipeline_artifacts, "clear_pipeline_caches", lambda: cache_clear.append(True))

    result = pipeline_artifacts.apply_split_configuration(split)

    with np.load(phase2_path, allow_pickle=False) as phase2, np.load(
        phase3_path, allow_pickle=False
    ) as phase3:
        assert phase2["X_train"].shape == (6, 3)
        assert phase2["y_train"].tolist() == [1, 1, 2, 2, 3, 3]
        assert phase3["P_train"].shape == (6, result["k"])
        assert phase3["P_test"].shape == (3, result["k"])
        assert phase3["P_unk"].shape == (2, result["k"])
        assert int(phase3["K"]) == result["k"]
        assert str(phase3["phase2_sha256"]) == hashlib.sha256(phase2_path.read_bytes()).hexdigest()

    assert result["k"] == 3
    assert result["pca_components_clamped"] is True
    assert result["counts"] == {"train": 6, "known_test": 3, "unknown_test": 2}
    assert cache_clear == [True]
