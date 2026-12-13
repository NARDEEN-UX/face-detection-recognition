"""Coordinated Phase 2/3 artifact updates and dependent cache invalidation."""

from __future__ import annotations

import os
import shutil
import tempfile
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


def _validate_workflow_split(split: dict[str, Any]) -> None:
    subjects = load_ground_truth().groupby("subject").size()
    identity_count = len(subjects)
    if split["n_unknown"] < 2 or split["n_unknown"] > identity_count - 2:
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


def _commit_artifacts(
    staged_paths: tuple[Path, Path],
    target_paths: tuple[Path, Path],
    backup_paths: tuple[Path, Path],
) -> None:
    for source, backup in zip(target_paths, backup_paths):
        if source.exists():
            shutil.copy2(source, backup)
    replaced: list[Path] = []
    try:
        for staged, target in zip(staged_paths, target_paths):
            os.replace(staged, target)
            replaced.append(target)
    except OSError:
        for target, backup in zip(target_paths, backup_paths):
            if backup.exists():
                os.replace(backup, target)
            elif target in replaced and target.exists():
                target.unlink()
        raise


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


def apply_split_configuration(split: dict[str, Any]) -> dict[str, Any]:
    """Rebuild and replace the saved Phase 2 and Phase 3 artifacts for a split."""

    _validate_workflow_split(split)
    current = load_phase2_dataset()
    candidate: Phase2Dataset = build_phase2_dataset(current.prep, split)
    component_count = _saved_component_count(PCA_ARTIFACT_PATH)
    phase2_path = PHASE2_DATASET_PATH
    phase3_path = PCA_ARTIFACT_PATH
    phase2_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".face-pipeline-", dir=phase2_path.parent) as temp_name:
        temp_dir = Path(temp_name)
        staged_phase2 = temp_dir / phase2_path.name
        staged_phase3 = temp_dir / phase3_path.name
        backup_phase2 = temp_dir / f"{phase2_path.stem}.backup.npz"
        backup_phase3 = temp_dir / f"{phase3_path.stem}.backup.npz"
        save_phase2_dataset(candidate, staged_phase2)
        pca_result = rebuild_phase3_artifact(
            staged_phase2,
            staged_phase3,
            component_count,
            clamp_component_count=True,
        )
        _commit_artifacts(
            (staged_phase2, staged_phase3),
            (phase2_path, phase3_path),
            (backup_phase2, backup_phase3),
        )

    clear_pipeline_caches()
    return {
        "split": candidate.split,
        "counts": dataset_summary(candidate)["counts"],
        "k": int(pca_result["components"]),
        "pca_components_clamped": int(pca_result["components"]) != component_count,
    }


def apply_pca_components(component_count: int) -> dict[str, int | str]:
    """Rebuild the Phase 3 artifact with the selected PCA component count."""

    result = rebuild_phase3_artifact(component_count=component_count)
    clear_pipeline_caches()
    return result
