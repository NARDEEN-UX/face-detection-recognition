"""Phase 3 PCA/eigenface implementation and diagnostics.

This follows notebook Cells 14--16 and keeps the full training rank in
memory, while exposing the saved Phase 3 artifact's final ``k=40`` choice.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.config import K_FINAL, PHASE3_NPZ_PATH, SKIP_FINAL
from app.core.preprocess import Phase2Dataset, load_phase2_dataset


class PCAFromScratch:
    """PCA using the small Gram matrix when the feature dimension is large."""

    def fit(self, X: np.ndarray) -> "PCAFromScratch":
        values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least two samples")
        self.mean_ = values.mean(axis=0)
        centered = values - self.mean_
        n_samples, n_features = centered.shape
        if n_samples <= n_features:
            gram = (centered @ centered.T) / (n_samples - 1)
            eigenvalues, vectors = np.linalg.eigh(gram)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues, vectors = eigenvalues[order], vectors[:, order]
            threshold = 1e-9 * max(float(eigenvalues[0]), 0.0)
            keep = eigenvalues > threshold
            eigenvalues, vectors = eigenvalues[keep], vectors[:, keep]
            faces = centered.T @ vectors
        else:
            covariance = (centered.T @ centered) / (n_samples - 1)
            eigenvalues, faces = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues, faces = eigenvalues[order], faces[:, order]
            threshold = 1e-9 * max(float(eigenvalues[0]), 0.0)
            keep = eigenvalues > threshold
            eigenvalues, faces = eigenvalues[keep], faces[:, keep]
        norms = np.linalg.norm(faces, axis=0)
        valid = norms > 0
        eigenvalues, faces = eigenvalues[valid], faces[:, valid] / norms[valid]
        self.eigenvalues_ = eigenvalues
        self.components_ = faces.T.astype(np.float32)
        total = float(eigenvalues.sum())
        self.explained_ratio_ = eigenvalues / total if total else np.zeros_like(eigenvalues)
        return self

    def transform(self, X: np.ndarray, k: int | None = None, skip: int = 0) -> np.ndarray:
        self._check_fitted()
        values = np.asarray(X, dtype=np.float64)
        final = len(self.components_) if k is None else int(k)
        if not 0 <= skip < final <= len(self.components_):
            raise ValueError("transform requires 0 <= skip < k <= components")
        return (values - self.mean_) @ self.components_[skip:final].T

    def inverse_transform(self, Z: np.ndarray, k: int | None = None) -> np.ndarray:
        self._check_fitted()
        values = np.asarray(Z, dtype=np.float64)
        final = values.shape[-1] if k is None else int(k)
        if final < 1 or final > len(self.components_) or values.shape[-1] < final:
            raise ValueError("invalid inverse_transform k")
        return self.mean_ + values[..., :final] @ self.components_[:final]

    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("PCAFromScratch must be fitted before use")


def loo_nn_acc(Z: np.ndarray, y: np.ndarray) -> float:
    values = np.asarray(Z, dtype=np.float64)
    labels = np.asarray(y)
    squared = (values * values).sum(axis=1)
    distances = squared[:, None] + squared[None, :] - 2 * values @ values.T
    np.fill_diagonal(distances, np.inf)
    return float((labels[distances.argmin(axis=1)] == labels).mean() * 100)


def verify_against_svd(pca: PCAFromScratch, X_train: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(X_train, dtype=np.float64)
    centered = values - values.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    svd_eigenvalues = singular_values ** 2 / (len(values) - 1)
    count = min(50, len(pca.eigenvalues_), len(svd_eigenvalues))
    relative = np.abs(pca.eigenvalues_[:count] - svd_eigenvalues[:count]) / np.maximum(svd_eigenvalues[:count], 1e-12)
    cosine_count = min(20, len(pca.components_), len(right_vectors))
    cosines = [abs(float(pca.components_[index] @ right_vectors[index])) for index in range(cosine_count)]
    reconstructed = pca.inverse_transform(pca.transform(values))
    orthonormality = pca.components_ @ pca.components_.T - np.eye(len(pca.components_))
    return {
        "components_kept": int(len(pca.components_)),
        "max_rel_eigenvalue_diff": float(relative.max()) if len(relative) else 0.0,
        "min_abs_cosine_top20": float(min(cosines)) if cosines else 0.0,
        "orthonormality_error": float(np.abs(orthonormality).max()),
        "max_full_reconstruction_error": float(np.abs(reconstructed - values).max()),
    }


def _energy_mse(
    pca: PCAFromScratch,
    X: np.ndarray,
    Z: np.ndarray,
    k_list: list[int],
    pixel_dim: int,
) -> list[float | None]:
    if not len(X):
        return [None] * len(k_list)
    centered = np.asarray(X, dtype=np.float64) - pca.mean_
    total_energy = (centered * centered).sum(axis=1)
    return [float(np.maximum(total_energy - (Z[:, :k] ** 2).sum(axis=1), 0).mean() / pixel_dim) for k in k_list]


def compute_k_analysis(pca: PCAFromScratch, X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray, X_unk: np.ndarray) -> dict[str, Any]:
    rank = len(pca.components_)
    k_list = sorted({1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, rank})
    z_train = pca.transform(X_train)
    z_test = pca.transform(X_test)
    z_unknown = pca.transform(X_unk)
    mse = {
        "train": _energy_mse(pca, X_train, z_train, k_list, X_train.shape[1]),
        "known_test": _energy_mse(pca, X_test, z_test, k_list, X_train.shape[1]),
        "unknown": _energy_mse(pca, X_unk, z_unknown, k_list, X_train.shape[1]),
    }
    loo = {str(skip): [loo_nn_acc(z_train[:, skip:k], y_train) if k > skip else None for k in k_list]
           for skip in (0, 1, 3)}
    best_accuracy = max(value for value in loo["0"] if value is not None)
    k_best = next(k for k, value in zip(k_list, loo["0"]) if value is not None and value >= best_accuracy - 0.5)
    cumulative = np.cumsum(pca.explained_ratio_)
    thresholds = {str(int(percent * 100)): int(np.searchsorted(cumulative, percent) + 1)
                  for percent in (0.90, 0.95, 0.99)}
    subject_ids = list(dict.fromkeys(np.asarray(y_train).tolist()))[:8]
    scatter = [{
        "subject": int(subject),
        "train": z_train[np.asarray(y_train) == subject, :2].tolist(),
        "known_test": z_test[np.asarray(y_test) == subject, :2].tolist(),
    } for subject in subject_ids]
    return {
        "k_list": k_list,
        "cumulative_variance": [{"k": index + 1, "variance_pct": float(value * 100)} for index, value in enumerate(cumulative)],
        "mse_curves": [{"k": k, "train": mse["train"][index], "known_test": mse["known_test"][index], "unknown": mse["unknown"][index]}
                       for index, k in enumerate(k_list)],
        "loo_accuracy_curves": [{"k": k, "skip_0": loo["0"][index], "skip_1": loo["1"][index], "skip_3": loo["3"][index]}
                                for index, k in enumerate(k_list)],
        "scatter_pc1_pc2": {"unknown": z_unknown[:, :2].tolist(), "subjects": scatter},
        "suggested_k": {"k90": thresholds["90"], "k95": thresholds["95"], "k99": thresholds["99"],
                        "k_best": int(k_best), "variance_kept_pct": float(cumulative[k_best - 1] * 100)},
        "svd_verification": verify_against_svd(pca, X_train),
    }


@dataclass(frozen=True)
class PCAState:
    pca: PCAFromScratch
    data: Phase2Dataset


@lru_cache(maxsize=8)
def get_pca_state(artifact_id: str | None = None) -> PCAState:
    if artifact_id is None:
        data = load_phase2_dataset()
    else:
        from app.core.pipeline_artifacts import resolve_pipeline_artifacts

        phase2_path, _ = resolve_pipeline_artifacts(artifact_id)
        data = load_phase2_dataset(phase2_path)
    return PCAState(PCAFromScratch().fit(data.X_train), data)


@lru_cache(maxsize=8)
def get_k_analysis(artifact_id: str | None = None) -> dict[str, Any]:
    state = get_pca_state(artifact_id)
    return compute_k_analysis(state.pca, state.data.X_train, state.data.y_train,
                              state.data.X_test, state.data.y_test, state.data.X_unk)


def load_saved_phase3_metadata(path: Path = PHASE3_NPZ_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"k": K_FINAL, "skip": SKIP_FINAL}
    with np.load(path, allow_pickle=False) as data:
        return {"k": int(data["K"]), "skip": int(data["skip"])}


def phase3_summary(artifact_id: str | None = None) -> dict[str, Any]:
    state = get_pca_state(artifact_id)
    analysis = get_k_analysis(artifact_id)
    if artifact_id is None:
        phase3_path = PHASE3_NPZ_PATH
    else:
        from app.core.pipeline_artifacts import resolve_pipeline_artifacts

        _, phase3_path = resolve_pipeline_artifacts(artifact_id)
    saved = load_saved_phase3_metadata(phase3_path)
    k_final = min(saved["k"], len(state.pca.components_))
    return {
        "n_train": int(state.data.X_train.shape[0]),
        "known_test_samples": int(state.data.X_test.shape[0]),
        "unknown_samples": int(state.data.X_unk.shape[0]),
        "pixel_dim": int(state.data.X_train.shape[1]),
        "total_eigenfaces": int(len(state.pca.components_)),
        "k_final": k_final,
        "skip_final": int(saved["skip"]),
        "variance_kept_pct": float(np.sum(state.pca.explained_ratio_[:k_final]) * 100),
        "k90": analysis["suggested_k"]["k90"], "k95": analysis["suggested_k"]["k95"],
        "k99": analysis["suggested_k"]["k99"], "k_best": analysis["suggested_k"]["k_best"],
        "svd_verification": analysis["svd_verification"],
    }
