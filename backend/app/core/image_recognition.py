"""Phase 2 image preprocessing and Phase 3 PCA projection for live faces."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import cv2
import numpy as np
from numpy.typing import NDArray

from app.config import PCA_ARTIFACT_PATH


FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]


@dataclass(frozen=True)
class PreprocessingSettings:
    margin: float
    width: int
    height: int
    equalization: str
    clip: float
    tile: int
    blur: float
    mask: bool
    mask_scale: float
    normalization: str


@dataclass(frozen=True)
class PCAImageModel:
    mean: FloatArray
    components: FloatArray
    preprocessing: PreprocessingSettings


def _scalar(archive: np.lib.npyio.NpzFile, name: str) -> Any:
    if name not in archive.files:
        raise ValueError(f"Phase 3 artifact is missing required value '{name}'")
    value = np.asarray(archive[name])
    if value.ndim != 0:
        raise ValueError(f"Phase 3 value '{name}' must be a scalar")
    return value.item()


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"Phase 3 value '{name}' must be a positive integer")
    return int(value)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Phase 3 preprocessing value '{name}' must be numeric")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"Phase 3 preprocessing value '{name}' must be finite")
    return number


def _settings(value: Any) -> PreprocessingSettings:
    if not isinstance(value, dict):
        raise ValueError("Phase 3 preprocessing metadata must be a JSON object")
    required = {
        "margin",
        "width",
        "height",
        "he",
        "clip",
        "tile",
        "blur",
        "mask",
        "mask_scale",
        "norm",
    }
    missing = required.difference(value)
    if missing:
        raise ValueError(f"Phase 3 preprocessing metadata is missing: {sorted(missing)}")

    width = _positive_integer(value["width"], "prep.width")
    height = _positive_integer(value["height"], "prep.height")
    equalization = value["he"]
    normalization = value["norm"]
    if not isinstance(equalization, str) or equalization not in {"none", "global", "clahe"}:
        raise ValueError(f"Unsupported Phase 2 histogram equalization mode: {equalization}")
    if not isinstance(normalization, str) or normalization not in {"scale01", "zscore", "unit"}:
        raise ValueError(f"Unsupported Phase 2 normalization mode: {normalization}")
    if not isinstance(value["mask"], bool):
        raise ValueError("Phase 2 preprocessing value 'mask' must be boolean")

    margin = _finite_number(value["margin"], "margin")
    clip = _finite_number(value["clip"], "clip")
    blur = _finite_number(value["blur"], "blur")
    mask_scale = _finite_number(value["mask_scale"], "mask_scale")
    tile = _positive_integer(value["tile"], "prep.tile")
    if clip <= 0 or mask_scale <= 0:
        raise ValueError("Phase 2 clip and mask scale must be positive")
    if blur != 0:
        raise ValueError("Live recognition does not support the saved Phase 2 blur setting")

    return PreprocessingSettings(
        margin=margin,
        width=width,
        height=height,
        equalization=equalization,
        clip=clip,
        tile=tile,
        blur=blur,
        mask=value["mask"],
        mask_scale=mask_scale,
        normalization=normalization,
    )


def load_pca_image_model_from(path: Path) -> PCAImageModel:
    """Load and validate the saved PCA transform and preprocessing metadata."""

    try:
        with np.load(path, allow_pickle=False) as archive:
            if "mean" not in archive.files or "components" not in archive.files:
                raise ValueError("Phase 3 artifact must contain its PCA mean and components")
            mean = np.asarray(archive["mean"], dtype=np.float64)
            components = np.asarray(archive["components"], dtype=np.float64)
            height = _positive_integer(_scalar(archive, "height"), "height")
            width = _positive_integer(_scalar(archive, "width"), "width")
            component_count = _positive_integer(_scalar(archive, "K"), "K")
            prep_text = str(_scalar(archive, "prep"))
    except (OSError, BadZipFile, KeyError) as exc:
        raise ValueError(f"Could not read Phase 3 PCA model at {path}: {exc}") from exc

    try:
        prep_value = json.loads(prep_text)
    except json.JSONDecodeError as exc:
        raise ValueError("Phase 3 preprocessing metadata must contain valid JSON") from exc
    preprocessing = _settings(prep_value)

    if mean.ndim != 1 or mean.size == 0 or not np.isfinite(mean).all():
        raise ValueError("Phase 3 PCA mean must be a finite non-empty vector")
    if (
        components.ndim != 2
        or components.shape[0] == 0
        or components.shape[1] == 0
        or not np.isfinite(components).all()
    ):
        raise ValueError("Phase 3 PCA components must be a finite non-empty matrix")
    if components.shape != (component_count, mean.size):
        raise ValueError("Phase 3 PCA component dimensions do not match the saved mean and K")
    if mean.size != height * width:
        raise ValueError("Phase 3 PCA dimensions do not match the saved image dimensions")
    if (preprocessing.height, preprocessing.width) != (height, width):
        raise ValueError("Phase 3 preprocessing dimensions do not match the saved image dimensions")

    return PCAImageModel(mean=mean, components=components, preprocessing=preprocessing)


@lru_cache(maxsize=1)
def load_pca_image_model() -> PCAImageModel:
    """Load the image-to-PCA transform once per process."""

    return load_pca_image_model_from(PCA_ARTIFACT_PATH)


def _histogram_equalize(gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
    histogram = np.bincount(gray.ravel(), minlength=256)
    cumulative = histogram.cumsum()
    cumulative_min = cumulative[cumulative > 0][0]
    denominator = max(1, gray.size - int(cumulative_min))
    lookup = np.round((cumulative - cumulative_min) / denominator * 255)
    return np.clip(lookup, 0, 255).astype(np.uint8)[gray]


def _ellipse_mask(height: int, width: int, scale: float) -> NDArray[np.bool_]:
    yy, xx = np.mgrid[0:height, 0:width]
    return (
        ((xx - (width - 1) / 2) / (width / 2 * scale)) ** 2
        + ((yy - (height - 1) / 2) / (height / 2 * scale)) ** 2
        <= 1
    )


def preprocess_detected_face(
    image: NDArray[np.uint8],
    box: tuple[int, int, int, int],
    settings: PreprocessingSettings,
) -> Float32Array:
    """Apply the saved Phase 2 crop, grayscale, resize, and normalization steps."""

    if image.ndim not in {2, 3} or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("Image must be grayscale or RGB")
    x1, y1, x2, y2 = (int(value) for value in box)
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 0 or box_height <= 0:
        raise ValueError("Detected face box must have positive dimensions")

    left = int(max(0, x1 - settings.margin * box_width))
    right = int(min(image.shape[1], x2 + settings.margin * box_width))
    top = int(max(0, y1 - settings.margin * box_height))
    bottom = int(min(image.shape[0], y2 + settings.margin * box_height))
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError("Detected face box produced an empty crop")

    if crop.ndim == 2:
        gray = crop
    else:
        rgb = crop.astype(np.float32)
        gray = np.round(0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    resized = cv2.resize(
        gray,
        (settings.width, settings.height),
        interpolation=cv2.INTER_AREA,
    )

    if settings.equalization == "global":
        equalized = _histogram_equalize(resized)
    elif settings.equalization == "clahe":
        equalized = cv2.createCLAHE(
            clipLimit=settings.clip,
            tileGridSize=(settings.tile, settings.tile),
        ).apply(resized)
    else:
        equalized = resized

    values = equalized.astype(np.float32)
    if settings.mask:
        mask = _ellipse_mask(settings.height, settings.width, settings.mask_scale)
        if not mask.any():
            raise ValueError("Phase 2 elliptical mask contains no pixels")
        values = np.where(mask, values, values[mask].mean()).astype(np.float32)

    if settings.normalization == "scale01":
        values = values / 255.0
    elif settings.normalization == "zscore":
        values = (values - values.mean()) / (values.std() + 1e-8)
    else:
        centered = values - values.mean()
        values = centered / (np.linalg.norm(centered) + 1e-8)

    return values.astype(np.float32).ravel()


def project_face(features: Float32Array, model: PCAImageModel) -> FloatArray:
    """Project a preprocessed face using the saved Phase 3 mean/components."""

    values = np.asarray(features, dtype=np.float64)
    if values.shape != model.mean.shape:
        raise ValueError(f"Preprocessed face must contain {model.mean.size} values")
    if not np.isfinite(values).all():
        raise ValueError("Preprocessed face contains non-finite values")
    return (values - model.mean) @ model.components.T
