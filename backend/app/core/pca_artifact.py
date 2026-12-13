"""Rebuild the Phase 3 PCA artifact from the saved Phase 2 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from app.config import PCA_ARTIFACT_PATH, PCA_COMPONENT_COUNT, PHASE2_DATASET_PATH


def _required(archive: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
    if name not in archive.files:
        raise ValueError(f"Phase 2 artifact is missing required array '{name}'")
    return np.asarray(archive[name])


def _matrix(archive: np.lib.npyio.NpzFile, name: str, allow_empty: bool = False) -> np.ndarray:
    values = np.asarray(_required(archive, name), dtype=np.float64)
    if values.ndim != 2 or (values.shape[0] == 0 and not allow_empty) or values.shape[1] == 0:
        raise ValueError(f"Phase 2 array '{name}' must be a non-empty 2D array")
    if not np.isfinite(values).all():
        raise ValueError(f"Phase 2 array '{name}' contains non-finite values")
    return values


def _labels(archive: np.lib.npyio.NpzFile, name: str, size: int) -> np.ndarray:
    values = _required(archive, name)
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError(f"Phase 2 labels '{name}' must contain finite numeric values")
    if values.ndim != 1 or values.size != size or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Phase 2 labels '{name}' must contain {size} integer values")
    return values.astype(np.int64)


def _metadata(archive: np.lib.npyio.NpzFile, name: str) -> str:
    values = _required(archive, name)
    if values.ndim != 0:
        raise ValueError(f"Phase 2 metadata '{name}' must be a scalar string")
    value = str(values.item())
    try:
        parsed: Any = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Phase 2 metadata '{name}' must contain valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Phase 2 metadata '{name}' must contain a JSON object")
    return value


def _project(values: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (values - mean) @ components.T


def rebuild_phase3_artifact(
    source_path: Path = PHASE2_DATASET_PATH,
    output_path: Path = PCA_ARTIFACT_PATH,
    component_count: int = PCA_COMPONENT_COUNT,
    clamp_component_count: bool = False,
) -> dict[str, int | str]:
    """Fit PCA on Phase 2 training vectors and atomically save all projections."""

    if component_count < 1:
        raise ValueError("PCA component count must be positive")

    with np.load(source_path, allow_pickle=False) as archive:
        train = _matrix(archive, "X_train")
        known_test = _matrix(archive, "X_test")
        unknown = _matrix(archive, "X_unk", allow_empty=True)
        train_labels = _labels(archive, "y_train", train.shape[0])
        known_test_labels = _labels(archive, "y_test", known_test.shape[0])
        unknown_labels = _labels(archive, "y_unk", unknown.shape[0])
        height = int(_required(archive, "height").item())
        width = int(_required(archive, "width").item())
        prep = _metadata(archive, "prep")
        split = _metadata(archive, "split")

    if not (train.shape[1] == known_test.shape[1] == unknown.shape[1] == height * width):
        raise ValueError("Phase 2 feature dimensions do not match the saved image dimensions")
    if not set(known_test_labels.tolist()).issubset(set(train_labels.tolist())):
        raise ValueError("Known test identities must be present in the training split")
    if set(train_labels.tolist()).intersection(unknown_labels.tolist()):
        raise ValueError("Unknown identities must not overlap the training split")
    if not clamp_component_count and component_count > min(train.shape[0] - 1, train.shape[1]):
        raise ValueError("PCA component count exceeds the maximum training-set rank")

    mean = train.mean(axis=0)
    centered = train - mean
    covariance = (centered @ centered.T) / (train.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    keep = eigenvalues > 1e-9 * eigenvalues[0]
    eigenvalues = eigenvalues[keep]
    eigenvectors = eigenvectors[:, keep]
    if component_count > eigenvalues.size:
        if clamp_component_count:
            component_count = int(eigenvalues.size)
        else:
            raise ValueError(
                f"Requested {component_count} components, but training data has rank {eigenvalues.size}"
            )
    if component_count < 1:
        raise ValueError("Training data has no usable PCA components")

    eigenfaces = centered.T @ eigenvectors
    eigenfaces /= np.linalg.norm(eigenfaces, axis=0)
    components = eigenfaces[:, :component_count].T.astype(np.float32)
    p_train = _project(train, mean, components)
    p_test = _project(known_test, mean, components)
    p_unknown = _project(unknown, mean, components)
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{output_path.stem}.",
            suffix=".npz",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(
                temporary_file,
                mean=mean,
                components=components,
                eigenvalues=eigenvalues,
                P_train=p_train,
                y_train=train_labels,
                P_test=p_test,
                y_test=known_test_labels,
                P_unk=p_unknown,
                y_unk=unknown_labels,
                K=component_count,
                skip=0,
                height=height,
                width=width,
                prep=prep,
                split=split,
                phase2_sha256=source_hash,
            )
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return {
        "source": str(source_path),
        "output": str(output_path),
        "source_sha256": source_hash,
        "components": component_count,
        "training_samples": int(train.shape[0]),
        "known_test_samples": int(known_test.shape[0]),
        "unknown_samples": int(unknown.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PHASE2_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=PCA_ARTIFACT_PATH)
    parser.add_argument("--components", type=int, default=PCA_COMPONENT_COUNT)
    args = parser.parse_args()
    print(json.dumps(rebuild_phase3_artifact(args.source, args.output, args.components), indent=2))


if __name__ == "__main__":
    main()
