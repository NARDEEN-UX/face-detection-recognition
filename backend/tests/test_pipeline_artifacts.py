import numpy as np

from app.core import pipeline_artifacts
from app.core.preprocess import Phase2Dataset


def test_custom_split_saves_temporary_artifacts_without_replacing_defaults(tmp_path, monkeypatch):
    candidate = Phase2Dataset(
        X_train=np.ones((4, 3), dtype=np.float32),
        y_train=np.array([1, 1, 2, 2]),
        X_test=np.ones((2, 3), dtype=np.float32),
        y_test=np.array([1, 2]),
        X_unk=np.ones((1, 3), dtype=np.float32),
        y_unk=np.array([3]),
        height=1,
        width=3,
        prep={"width": 3, "height": 1, "he": "none", "norm": "scale01", "mask": True},
        split={"n_unknown": 1, "n_train": 2, "seed": 3, "mode": "random"},
    )
    canonical_phase2 = tmp_path / "canonical-phase2.npz"
    canonical_phase3 = tmp_path / "canonical-phase3.npz"
    canonical_phase2.write_bytes(b"canonical phase 2")
    canonical_phase3.write_bytes(b"canonical phase 3")

    monkeypatch.setattr(pipeline_artifacts, "PHASE2_DATASET_PATH", canonical_phase2)
    monkeypatch.setattr(pipeline_artifacts, "PCA_ARTIFACT_PATH", canonical_phase3)
    monkeypatch.setattr(pipeline_artifacts, "_validate_workflow_split", lambda config: None)
    monkeypatch.setattr(pipeline_artifacts, "load_phase2_dataset", lambda path: candidate)
    monkeypatch.setattr(pipeline_artifacts, "build_phase2_dataset", lambda prep, config: candidate)
    monkeypatch.setattr(pipeline_artifacts, "_saved_component_count", lambda path: 3)

    def save_dataset(data, path):
        path.write_bytes(b"temporary phase 2")

    def rebuild(phase2_path, phase3_path, component_count, clamp_component_count=False):
        phase3_path.write_bytes(b"temporary phase 3")
        return {"components": component_count}

    monkeypatch.setattr(pipeline_artifacts, "save_phase2_dataset", save_dataset)
    monkeypatch.setattr(pipeline_artifacts, "rebuild_phase3_artifact", rebuild)

    result = pipeline_artifacts.apply_split_configuration(candidate.split, candidate.prep)
    temporary_phase2, temporary_phase3 = pipeline_artifacts.resolve_pipeline_artifacts(result["artifact_id"])

    assert temporary_phase2 != canonical_phase2
    assert temporary_phase3 != canonical_phase3
    assert temporary_phase2.read_bytes() == b"temporary phase 2"
    assert temporary_phase3.read_bytes() == b"temporary phase 3"
    assert canonical_phase2.read_bytes() == b"canonical phase 2"
    assert canonical_phase3.read_bytes() == b"canonical phase 3"
    assert result["counts"] == {"train": 4, "known_test": 2, "unknown_test": 1}
    assert result["k"] == 3
    assert result["prep"]["he"] == "none"
    assert result["prep"]["norm"] == "scale01"
    assert result["prep"]["mask"] is True
