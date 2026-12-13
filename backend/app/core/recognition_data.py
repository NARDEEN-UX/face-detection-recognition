"""Load and validate the saved Phase 3 PCA projections."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from app.config import PCA_ARTIFACT_PATH


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
UNKNOWN_SPLIT_SEED = 42


@dataclass(frozen=True)
class RecognitionData:
    train: FloatArray
    train_labels: IntArray
    known_test: FloatArray
    known_test_labels: IntArray
    unknown: FloatArray
    unknown_labels: IntArray
    unknown_calibration_labels: tuple[int, ...]
    unknown_evaluation_labels: tuple[int, ...]
    component_count: int


def _read_array(archive: np.lib.npyio.NpzFile, name: str, dtype: np.dtype) -> np.ndarray:
    if name not in archive.files:
        raise ValueError(f"Phase 3 artifact is missing required array '{name}'")
    values = np.asarray(archive[name], dtype=dtype)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"Phase 3 array '{name}' must be a non-empty 2D array")
    if not np.isfinite(values).all():
        raise ValueError(f"Phase 3 array '{name}' contains non-finite values")
    return values


def _read_labels(archive: np.lib.npyio.NpzFile, name: str, expected_count: int) -> IntArray:
    if name not in archive.files:
        raise ValueError(f"Phase 3 artifact is missing required array '{name}'")
    raw_labels = np.asarray(archive[name])
    if not np.issubdtype(raw_labels.dtype, np.number) or not np.isfinite(raw_labels).all():
        raise ValueError(f"Phase 3 labels '{name}' must contain finite numeric values")
    if not np.equal(raw_labels, np.floor(raw_labels)).all():
        raise ValueError(f"Phase 3 labels '{name}' must contain integer values")
    labels = raw_labels.astype(np.int64)
    if labels.ndim != 1 or labels.shape[0] != expected_count:
        raise ValueError(f"Phase 3 labels '{name}' must have shape ({expected_count},)")
    return labels


@lru_cache(maxsize=1)
def load_recognition_data() -> RecognitionData:
    """Load projections and reserve unknown identities for calibration."""

    return load_recognition_data_from(PCA_ARTIFACT_PATH)


def load_recognition_data_from(path: Path) -> RecognitionData:
    """Load a PCA artifact from a path, validating its arrays and split labels."""

    try:
        with np.load(path, allow_pickle=False) as archive:
            train = _read_array(archive, "P_train", np.dtype(np.float64))
            known_test = _read_array(archive, "P_test", np.dtype(np.float64))
            unknown = _read_array(archive, "P_unk", np.dtype(np.float64))
            train_labels = _read_labels(archive, "y_train", train.shape[0])
            known_test_labels = _read_labels(archive, "y_test", known_test.shape[0])
            unknown_labels = _read_labels(archive, "y_unk", unknown.shape[0])
    except (OSError, BadZipFile, KeyError) as exc:
        raise ValueError(f"Could not read Phase 3 PCA artifact at {path}: {exc}") from exc

    if not (train.shape[1] == known_test.shape[1] == unknown.shape[1]):
        raise ValueError("Phase 3 projection arrays have inconsistent feature dimensions")
    known_identities = set(train_labels.tolist())
    if not set(known_test_labels.tolist()).issubset(known_identities):
        raise ValueError("Known test labels contain identities missing from training")
    unknown_identities = set(unknown_labels.tolist())
    if known_identities.intersection(unknown_identities):
        raise ValueError("Unknown labels overlap identities in the training split")
    if unknown_identities & set(known_test_labels.tolist()):
        raise ValueError("Unknown labels overlap identities in the known test split")

    ordered_unknown = np.asarray(sorted(unknown_identities), dtype=np.int64)
    if ordered_unknown.size < 2:
        raise ValueError("At least two unknown identities are required to split calibration and evaluation")
    shuffled_unknown = np.random.default_rng(UNKNOWN_SPLIT_SEED).permutation(ordered_unknown)
    calibration_count = ordered_unknown.size // 2
    calibration_labels = tuple(int(value) for value in shuffled_unknown[:calibration_count])
    evaluation_labels = tuple(int(value) for value in shuffled_unknown[calibration_count:])

    return RecognitionData(
        train=train,
        train_labels=train_labels,
        known_test=known_test,
        known_test_labels=known_test_labels,
        unknown=unknown,
        unknown_labels=unknown_labels,
        unknown_calibration_labels=calibration_labels,
        unknown_evaluation_labels=evaluation_labels,
        component_count=train.shape[1],
    )
