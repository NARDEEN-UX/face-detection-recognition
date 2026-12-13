"""Coordinated Phase 2/3 artifact updates and dependent cache invalidation."""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from app.config import K_FINAL, PCA_ARTIFACT_PATH, PHASE2_DATASET_PATH
from app.core.dataset import load_ground_truth
from app.core.pca_artifact import rebuild_phase3_artifact
from app.core.preprocess import (
    Phase2Dataset,
    build_phase2_dataset,
    dataset_summary,
    load_phase2_dataset,
    save_phase2_dataset,
)

_TEMP_DIRECTORY = tempfile.TemporaryDirectory(prefix="face-pipeline-")
_TEMP_ROOT = Path(_TEMP_DIRECTORY.name)
_TEMP_ARTIFACTS: dict[str, tuple[Path, Path]] = {}


def _validate_workflow_split(split: dict[str, Any]) -> None:
    subjects = load_ground_truth().groupby("subject").size()
    identity_count = len(subjects)
    if split["n_unknown"] < 0 or split["n_unknown"] > identity_count - 2:
        raise ValueError("Unknown identities must leave at least two identities for training and evaluation")
    if split["n_train"] < 2 or split["n_train"] >= int(subjects.min()):
        raise ValueError(
            f"Train images per identity must be between 2 and {int(subjects.min()) - 1}"
        )


def _saved_component_count(path: Path) -> int:
    if not path.exists():
        return K_FINAL
    with np.load(path, allow_pickle=False) as archive:
        return int(archive["K"])


def clear_pipeline_caches() -> None:
    from app.api.phase6 import clear_evaluation_cache
    from app.core.image_recognition import load_pca_image_model
    from app.core.pca import get_k_analysis, get_pca_state
    from app.core.preprocess import load_phase2_dataset
    from app.core.recognition_data import load_recognition_data

    load_phase2_dataset.cache_clear()
    get_pca_state.cache_clear()
    get_k_analysis.cache_clear()
    load_recognition_data.cache_clear()
    load_pca_image_model.cache_clear()
    clear_evaluation_cache()


def resolve_pipeline_artifacts(artifact_id: str | None = None) -> tuple[Path, Path]:
    """Return canonical artifacts or the temporary artifact pair for this session."""
    if artifact_id is None:
        return PHASE2_DATASET_PATH, PCA_ARTIFACT_PATH
    try:
        return _TEMP_ARTIFACTS[artifact_id]
    except KeyError as exc:
        raise ValueError("Temporary pipeline artifact was not found; reload the saved defaults") from exc


def _new_artifact_paths() -> tuple[str, Path, Path]:
    artifact_id = uuid.uuid4().hex
    directory = _TEMP_ROOT / artifact_id
    directory.mkdir(parents=True, exist_ok=False)
    return artifact_id, directory / "phase2_dataset.npz", directory / "phase3_pca.npz"


def apply_split_configuration(
    split: dict[str, Any],
    prep: dict[str, Any] | None = None,
    artifact_id: str | None = None,
) -> dict[str, Any]:
    """Save customized Phase 2 and matching PCA artifacts without changing defaults."""
    _validate_workflow_split(split)
    current_phase2, current_phase3 = resolve_pipeline_artifacts(artifact_id)
    current = load_phase2_dataset(current_phase2)
    selected_prep = {**current.prep, **(prep or {})}
    selected_prep.update({"he": "none", "norm": "scale01", "mask": True})
    candidate: Phase2Dataset = build_phase2_dataset(selected_prep, split)
    component_count = _saved_component_count(current_phase3)
    new_id, phase2_path, phase3_path = _new_artifact_paths()
    save_phase2_dataset(candidate, phase2_path)
    pca_result = rebuild_phase3_artifact(
        phase2_path,
        phase3_path,
        component_count,
        clamp_component_count=True,
    )
    _TEMP_ARTIFACTS[new_id] = (phase2_path, phase3_path)
    return {
        "artifact_id": new_id,
        "split": candidate.split,
        "prep": candidate.prep,
        "counts": dataset_summary(candidate)["counts"],
        "k": int(pca_result["components"]),
        "pca_components_clamped": int(pca_result["components"]) != component_count,
    }


def apply_pca_components(component_count: int, artifact_id: str | None = None) -> dict[str, int | str]:
    """Save a customized PCA artifact while leaving the canonical files untouched."""
    source_phase2, _ = resolve_pipeline_artifacts(artifact_id)
    new_id, phase2_path, phase3_path = _new_artifact_paths()
    shutil.copy2(source_phase2, phase2_path)
    result = rebuild_phase3_artifact(phase2_path, phase3_path, component_count)
    _TEMP_ARTIFACTS[new_id] = (phase2_path, phase3_path)
    result["artifact_id"] = new_id
    return result
