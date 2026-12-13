"""Phase 2 face preprocessing, dataset splitting, and comparisons.

The numerical operations in this module intentionally mirror notebook Cells
10--13.  The saved NPZ artifact is used for the normal API path; custom
preprocessing or split parameters build the same arrays in memory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from app.config import (
    AUTO_DETECTION_CACHE_PATH,
    FALLBACK_TO_GT,
    LABEL_DIR,
    MIN_IOU,
    PHASE2_NPZ_PATH,
    PREP,
    SPLIT,
)
from app.core import detector as detector_core
from app.core.dataset import clear_dataset_cache, load_ground_truth
from app.core.detector import detect_auto, encode_image_data_uri, iou
from app.core.image_io import read_image


VALID_EQUALIZATIONS = {"none", "global", "clahe"}
VALID_NORMALIZATIONS = {"scale01", "zscore", "unit"}
# Bump when Auto Hybrid logic or the cached result schema changes.
_DETECTION_CACHE_VERSION = 1
_LABEL_SOURCE_SIGNATURE: str | None = None
_DETECTION_CACHE_LOCK = RLock()
_DETECTION_COLUMNS = (
    "subject", "img_no", "full_path", "crop_path", "found", "used_gt",
    "iou", "dx1", "dy1", "dx2", "dy2",
)
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Phase2Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_unk: np.ndarray
    y_unk: np.ndarray
    height: int
    width: int
    prep: dict[str, Any]
    split: dict[str, Any]


def _copy_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items()}


def _validate_prep(config: dict[str, Any]) -> dict[str, Any]:
    result = {**PREP, **config}
    if result["he"] not in VALID_EQUALIZATIONS:
        raise ValueError("he must be one of none, global, clahe")
    if result["norm"] not in VALID_NORMALIZATIONS:
        raise ValueError("norm must be one of scale01, zscore, unit")
    if int(result["width"]) < 1 or int(result["height"]) < 1:
        raise ValueError("width and height must be positive")
    if float(result["clip"]) <= 0 or int(result["tile"]) < 1:
        raise ValueError("clip and tile must be positive")
    if float(result["blur"]) < 0 or float(result["mask_scale"]) <= 0:
        raise ValueError("blur must be non-negative and mask_scale must be positive")
    return {
        "margin": float(result["margin"]),
        "width": int(result["width"]),
        "height": int(result["height"]),
        "he": str(result["he"]),
        "clip": float(result["clip"]),
        "tile": int(result["tile"]),
        "blur": float(result["blur"]),
        "mask": bool(result["mask"]),
        "mask_scale": float(result["mask_scale"]),
        "norm": str(result["norm"]),
    }


def _validate_split(config: dict[str, Any]) -> dict[str, Any]:
    result = {**SPLIT, **config}
    if result["mode"] not in {"random", "first n"}:
        raise ValueError("mode must be random or first n")
    if int(result["n_unknown"]) < 0 or int(result["n_train"]) < 0:
        raise ValueError("n_unknown and n_train must be non-negative")
    return {
        "n_unknown": int(result["n_unknown"]),
        "n_train": int(result["n_train"]),
        "seed": int(result["seed"]),
        "mode": str(result["mode"]),
    }


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert RGB input using the notebook's explicit luminance formula."""

    if img.ndim == 2:
        return np.asarray(img, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError("Expected a grayscale or RGB image")
    f = img.astype(np.float32)
    return np.round(0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).clip(0, 255).astype(np.uint8)


def crop_face(img: np.ndarray, box: tuple[int, int, int, int] | list[int], margin: float = 0.0) -> np.ndarray:
    x1, y1, x2, y2 = [float(value) for value in box]
    width, height = x2 - x1, y2 - y1
    left = int(max(0, x1 - margin * width))
    right = int(min(img.shape[1], x2 + margin * width))
    top = int(max(0, y1 - margin * height))
    bottom = int(min(img.shape[0], y2 + margin * height))
    if right <= left or bottom <= top:
        raise ValueError("Face box does not overlap the image")
    return img[top:bottom, left:right]


def face_to_gray(img: np.ndarray, box: tuple[int, int, int, int] | list[int], margin: float,
                 width: int, height: int) -> np.ndarray:
    gray_crop = to_gray(crop_face(img, box, margin))
    return cv2.resize(gray_crop, (int(width), int(height)), interpolation=cv2.INTER_AREA)


def hist_equalize(g: np.ndarray) -> np.ndarray:
    """Histogram equalization from scratch using a normalized CDF LUT."""

    gray = np.asarray(g, dtype=np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    nonzero = cdf[cdf > 0]
    cdf_min = int(nonzero[0]) if len(nonzero) else 0
    denominator = max(1, gray.size - cdf_min)
    lut = np.round((cdf - cdf_min) / denominator * 255).clip(0, 255).astype(np.uint8)
    return lut[gray]


def ellipse_mask(h: int, w: int, scale: float = 1.0) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return (((xx - (w - 1) / 2) / (w / 2 * scale)) ** 2
            + ((yy - (h - 1) / 2) / (h / 2 * scale)) ** 2) <= 1


def preprocess_stages(g: np.ndarray, he: str = "global", clip: float = 2.0,
                      tile: int = 4, blur: float = 0.0, mask: bool = False,
                      mask_scale: float = 1.0, norm: str = "zscore") -> tuple[np.ndarray, np.ndarray]:
    gray = np.asarray(g, dtype=np.uint8)
    if he not in VALID_EQUALIZATIONS:
        raise ValueError("he must be one of none, global, clahe")
    if norm not in VALID_NORMALIZATIONS:
        raise ValueError("norm must be one of scale01, zscore, unit")
    if he == "global":
        equalized = hist_equalize(gray)
    elif he == "clahe":
        equalized = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(gray)
    else:
        equalized = gray.copy()
    x = equalized.astype(np.float32)
    if blur > 0:
        x = ndi.gaussian_filter(x, float(blur))
    if mask:
        m = ellipse_mask(*x.shape, float(mask_scale))
        x = np.where(m, x, x[m].mean()).astype(np.float32)
    if norm == "scale01":
        x = x / 255.0
    elif norm == "zscore":
        x = (x - x.mean()) / (x.std() + 1e-8)
    else:
        centered = x - x.mean()
        x = centered / (np.linalg.norm(centered) + 1e-8)
    return equalized.astype(np.uint8), x.astype(np.float32)


def preprocess_gray(g: np.ndarray, **kwargs: Any) -> np.ndarray:
    return preprocess_stages(g, **kwargs)[1]


def _label_source_signature() -> str:
    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {LABEL_DIR}")
    digest = hashlib.sha256()
    for path in sorted(path for path in LABEL_DIR.iterdir() if path.is_file()):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _detection_input_signature(frame: pd.DataFrame, label_signature: str) -> str:
    images = []
    for path in frame["full_path"]:
        image_path = Path(path)
        stat = image_path.stat()
        images.append((str(image_path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    detector_settings = {
        "cache_version": _DETECTION_CACHE_VERSION,
        "label_signature": label_signature,
        "annotations": frame[["subject", "img_no", "x1", "y1", "x2", "y2"]].values.tolist(),
        "images": images,
        "auto_hybrid": {
            "skin_fallback": True,
            "min_iou": MIN_IOU,
            "fallback_to_gt": FALLBACK_TO_GT,
            "haar": {
                "scale_factor": detector_core.HAAR_SCALE_FACTOR,
                "min_neighbors": detector_core.HAAR_MIN_NEIGHBORS,
                "min_size": detector_core.HAAR_MIN_SIZE,
                "equalize": detector_core.HAAR_EQUALIZE,
                "width_scale": detector_core.HAAR_WIDTH_SCALE,
                "height_stretch": detector_core.HAAR_HEIGHT_STRETCH,
                "vertical_shift": detector_core.HAAR_VERTICAL_SHIFT,
            },
            "skin": detector_core.SKIN_PARAMS,
            "opencv_version": cv2.__version__,
        },
    }
    encoded = json.dumps(detector_settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_detection_cache(signature: str, source: pd.DataFrame) -> pd.DataFrame | None:
    cache_path = AUTO_DETECTION_CACHE_PATH
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as archive:
            if str(archive["signature"].item()) != signature:
                return None
            values = {column: archive[column] for column in _DETECTION_COLUMNS}
        if any(len(values[column]) != len(source) for column in _DETECTION_COLUMNS):
            raise ValueError("Cached detection rows do not match the dataset size")
        for column in ("subject", "img_no"):
            if not np.array_equal(values[column], source[column].to_numpy(dtype=np.int64)):
                raise ValueError(f"Cached detection column '{column}' does not match the dataset")
        for column in ("full_path", "crop_path"):
            expected = source[column].map(str).to_numpy(dtype=str)
            if not np.array_equal(values[column], expected):
                raise ValueError(f"Cached detection column '{column}' does not match the dataset")
        if not np.isfinite(values["iou"]).all():
            raise ValueError("Cached detection IoU values are not finite")
    except (EOFError, KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        _LOGGER.warning("Ignoring invalid Auto Hybrid detection cache %s: %s", cache_path, exc)
        return None
    return pd.DataFrame(values, columns=_DETECTION_COLUMNS)


def _save_detection_cache(frame: pd.DataFrame, signature: str) -> None:
    path = AUTO_DETECTION_CACHE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.stem}.",
            suffix=".npz",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(
                temporary_file,
                signature=np.asarray(signature),
                subject=frame["subject"].to_numpy(dtype=np.int64),
                img_no=frame["img_no"].to_numpy(dtype=np.int64),
                full_path=frame["full_path"].map(str).to_numpy(dtype=str),
                crop_path=frame["crop_path"].map(str).to_numpy(dtype=str),
                found=frame["found"].to_numpy(dtype=np.bool_),
                used_gt=frame["used_gt"].to_numpy(dtype=np.bool_),
                iou=frame["iou"].to_numpy(dtype=np.float64),
                dx1=frame["dx1"].to_numpy(dtype=np.int64),
                dy1=frame["dy1"].to_numpy(dtype=np.int64),
                dx2=frame["dx2"].to_numpy(dtype=np.int64),
                dy2=frame["dy2"].to_numpy(dtype=np.int64),
            )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


@lru_cache(maxsize=1)
def _get_detection_dataframe(signature: str) -> pd.DataFrame:
    source = load_ground_truth().reset_index(drop=True).copy()
    cached = _load_detection_cache(signature, source)
    if cached is not None:
        _LOGGER.info("Reusing saved Auto Hybrid detection results from %s", AUTO_DETECTION_CACHE_PATH)
        return cached

    rows: list[dict[str, Any]] = []
    for row in source.itertuples(index=False):
        image_bgr = read_image(row.full_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read {row.full_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        gt = (int(row.x1), int(row.y1), int(row.x2), int(row.y2))
        detected = detect_auto(image)
        score = iou(detected, gt)
        found = detected is not None and score >= MIN_IOU
        box = detected if found or not FALLBACK_TO_GT else gt
        rows.append({
            "subject": int(row.subject), "img_no": int(row.img_no),
            "full_path": str(row.full_path), "crop_path": str(row.crop_path),
            "found": bool(found), "used_gt": not found, "iou": float(score),
            "dx1": int(box[0]), "dy1": int(box[1]), "dx2": int(box[2]), "dy2": int(box[3]),
        })
    result = pd.DataFrame(rows, columns=_DETECTION_COLUMNS)
    _save_detection_cache(result, signature)
    _LOGGER.info("Saved Auto Hybrid detection results to %s", AUTO_DETECTION_CACHE_PATH)
    return result


def get_detection_dataframe() -> pd.DataFrame:
    """Load saved Auto Hybrid results or detect again when an input changes."""

    global _LABEL_SOURCE_SIGNATURE
    with _DETECTION_CACHE_LOCK:
        label_signature = _label_source_signature()
        if label_signature != _LABEL_SOURCE_SIGNATURE:
            clear_dataset_cache()
            _LABEL_SOURCE_SIGNATURE = label_signature
        frame = load_ground_truth().reset_index(drop=True)
        signature = _detection_input_signature(frame, label_signature)
        return _get_detection_dataframe(signature)


@lru_cache(maxsize=1)
def _gray_faces(margin: float, width: int, height: int) -> tuple[np.ndarray, ...]:
    frame = get_detection_dataframe()
    faces = []
    for row in frame.itertuples(index=False):
        image_bgr = read_image(row.full_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(row.full_path)
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        faces.append(face_to_gray(image, (row.dx1, row.dy1, row.dx2, row.dy2), margin, width, height))
    return tuple(faces)


def make_split(subjects: np.ndarray, n_unknown: int = 10, n_train: int = 10,
               seed: int = 0, mode: str = "random") -> np.ndarray:
    subjects = np.asarray(subjects)
    unique = np.unique(subjects)
    if n_unknown > len(unique):
        raise ValueError("n_unknown cannot exceed the number of subjects")
    if mode not in {"random", "first n"}:
        raise ValueError("mode must be random or first n")
    rng = np.random.default_rng(seed)
    unknown = set(rng.choice(unique, n_unknown, replace=False).tolist()) if n_unknown else set()
    role = np.empty(len(subjects), dtype=object)
    for subject in unique:
        indices = np.where(subjects == subject)[0]
        if subject in unknown:
            role[indices] = "unknown"
            continue
        order = rng.permutation(len(indices)) if mode == "random" else np.arange(len(indices))
        if n_train > len(indices):
            raise ValueError("n_train cannot exceed images per subject")
        role[indices[order[:n_train]]] = "train"
        role[indices[order[n_train:]]] = "test"
    return role


def _load_npz() -> Phase2Dataset:
    with np.load(PHASE2_NPZ_PATH, allow_pickle=False) as data:
        prep = json.loads(str(data["prep"].item()))
        split = json.loads(str(data["split"].item()))
        return Phase2Dataset(
            X_train=data["X_train"], y_train=data["y_train"],
            X_test=data["X_test"], y_test=data["y_test"],
            X_unk=data["X_unk"], y_unk=data["y_unk"],
            height=int(data["height"]), width=int(data["width"]),
            prep=prep, split=split,
        )


@lru_cache(maxsize=1)
def load_phase2_dataset() -> Phase2Dataset:
    if not PHASE2_NPZ_PATH.exists():
        return build_phase2_dataset(PREP, SPLIT)
    return _load_npz()


def build_phase2_dataset(prep: dict[str, Any] | None = None, split: dict[str, Any] | None = None) -> Phase2Dataset:
    prep_config = _validate_prep(prep or PREP)
    split_config = _validate_split(split or SPLIT)
    frame = get_detection_dataframe()
    faces = _gray_faces(prep_config["margin"], prep_config["width"], prep_config["height"])
    x_all = np.stack([preprocess_gray(face, **{key: prep_config[key] for key in (
        "he", "clip", "tile", "blur", "mask", "mask_scale", "norm")})
                      .ravel() for face in faces]).astype(np.float32)
    labels = frame.subject.to_numpy(dtype=np.int64)
    roles = make_split(labels, **split_config)
    train, test, unknown = roles == "train", roles == "test", roles == "unknown"
    return Phase2Dataset(x_all[train], labels[train], x_all[test], labels[test],
                         x_all[unknown], labels[unknown], prep_config["height"],
                         prep_config["width"], prep_config, split_config)


def save_phase2_dataset(data: Phase2Dataset, path: Path = PHASE2_NPZ_PATH) -> None:
    """Atomically save all Phase 2 arrays and the configuration that produced them."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.stem}.",
            suffix=".npz",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(
                temporary_file,
                X_train=data.X_train,
                y_train=data.y_train,
                X_test=data.X_test,
                y_test=data.y_test,
                X_unk=data.X_unk,
                y_unk=data.y_unk,
                height=data.height,
                width=data.width,
                prep=json.dumps(data.prep, sort_keys=True),
                split=json.dumps(data.split, sort_keys=True),
            )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def phase2_data(prep: dict[str, Any] | None = None, split: dict[str, Any] | None = None) -> Phase2Dataset:
    if prep is None and split is None:
        return load_phase2_dataset()
    requested_prep = _validate_prep(prep or load_phase2_dataset().prep)
    requested_split = _validate_split(split or load_phase2_dataset().split)
    saved = load_phase2_dataset()
    if requested_prep == saved.prep and requested_split == saved.split:
        return saved
    return build_phase2_dataset(requested_prep, requested_split)


def dataset_summary(data: Phase2Dataset | None = None) -> dict[str, Any]:
    data = data or load_phase2_dataset()
    sets = {"train": (data.X_train, data.y_train), "known_test": (data.X_test, data.y_test), "unknown": (data.X_unk, data.y_unk)}
    summary = {
        name: {"images": int(len(x)), "identities": int(len(np.unique(y))),
               "vector_length": int(x.shape[1]), "mean": float(x.mean()), "std": float(x.std())}
        for name, (x, y) in sets.items()
    }
    counts = {"train": summary["train"]["images"],
              "known_test": summary["known_test"]["images"],
              "unknown_test": summary["unknown"]["images"]}
    summary["unknown_test"] = summary["unknown"]
    return {"counts": counts, "summary": summary}


def _distances(X: np.ndarray) -> np.ndarray:
    squared = (X * X).sum(axis=1)
    distances = squared[:, None] + squared[None, :] - 2 * X @ X.T
    return np.sqrt(np.maximum(distances, 0.0))


def _separability(X: np.ndarray, subjects: np.ndarray) -> tuple[float, float]:
    distances = _distances(X)
    same = subjects[:, None] == subjects[None, :]
    diagonal = np.eye(len(X), dtype=bool)
    between = distances[~same].mean()
    within = distances[same & ~diagonal].mean()
    distances[diagonal] = np.inf
    accuracy = float((subjects[distances.argmin(axis=1)] == subjects).mean() * 100)
    return float(between / within) if within else 0.0, accuracy


@lru_cache(maxsize=1)
def _comparison_cache() -> list[dict[str, Any]]:
    return []


def compare_preprocessing_options(force: bool = False) -> dict[str, Any]:
    cached = _comparison_cache()
    if cached and not force:
        return cached[0]
    base = load_phase2_dataset().prep
    frames = get_detection_dataframe()
    faces = _gray_faces(float(base["margin"]), int(base["width"]), int(base["height"]))
    labels = frames.subject.to_numpy(dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for he in ("none", "global", "clahe"):
        for norm in ("scale01", "zscore"):
            for mask in (False, True):
                kwargs = {**base, "he": he, "norm": norm, "mask": mask}
                x = np.stack([preprocess_gray(face, **{key: kwargs[key] for key in (
                    "he", "clip", "tile", "blur", "mask", "mask_scale", "norm")})
                              .ravel() for face in faces]).astype(np.float32)
                ratio, accuracy = _separability(x, labels)
                rows.append({"option": f"{he} | {norm} | {'mask' if mask else 'no mask'}",
                             "he": he, "norm": norm, "mask": mask,
                             "1-NN accuracy %": accuracy, "separability ratio": ratio})
    rows.sort(key=lambda row: row["1-NN accuracy %"], reverse=True)
    samples = []
    sample_indices = np.where(labels == 1)[0][::2][:8]
    for he in ("none", "global", "clahe"):
        images = []
        for index in sample_indices:
            final = preprocess_gray(faces[index], **{key: {**base, "he": he, "norm": "zscore", "mask": False}[key] for key in (
                "he", "clip", "tile", "blur", "mask", "mask_scale", "norm")})
            display = _float_to_uint8(final)
            images.append(encode_image_data_uri(display, ".png"))
        samples.append({"he": he, "images": images})
    result = {"table": rows, "samples": samples}
    cached.clear()
    cached.append(result)
    return result


def _float_to_uint8(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    minimum, maximum = float(values.min()), float(values.max())
    if minimum >= 0 and maximum <= 1:
        return np.round(values * 255).clip(0, 255).astype(np.uint8)
    if maximum <= minimum:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.round((values - minimum) / (maximum - minimum) * 255).clip(0, 255).astype(np.uint8)


def sample_for_preview(subject: int, img_no: int) -> tuple[np.ndarray, tuple[int, int, int, int], dict[str, Any]]:
    frame = get_detection_dataframe()
    rows = frame[(frame.subject == subject) & (frame.img_no == img_no)]
    if rows.empty:
        raise KeyError(f"Sample s{subject:02d}/{img_no:02d} does not exist")
    row = rows.iloc[0]
    image_bgr = read_image(row.full_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(str(row.full_path))
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    box = (int(row.dx1), int(row.dy1), int(row.dx2), int(row.dy2))
    return image, box, {"subject": int(subject), "img_no": int(img_no), "used_gt": bool(row.used_gt), "found": bool(row.found)}


def preview_payload(image: np.ndarray, box: tuple[int, int, int, int], prep: dict[str, Any]) -> dict[str, Any]:
    config = _validate_prep(prep)
    crop = crop_face(image, box, config["margin"])
    gray = face_to_gray(image, box, config["margin"], config["width"], config["height"])
    equalized, final = preprocess_stages(gray, **{key: config[key] for key in (
        "he", "clip", "tile", "blur", "mask", "mask_scale", "norm")})
    before_hist = np.bincount(gray.ravel(), minlength=256).astype(int).tolist()
    after_hist = np.bincount(equalized.ravel(), minlength=256).astype(int).tolist()
    return {
        "crop": encode_image_data_uri(crop, ".jpg"),
        "gray_resized": encode_image_data_uri(gray, ".png"),
        "equalized": encode_image_data_uri(equalized, ".png"),
        "final_preprocessed": encode_image_data_uri(_float_to_uint8(final), ".png"),
        "gray_hist": before_hist, "eq_hist": after_hist,
        "cdf_before": (np.cumsum(before_hist) / gray.size).tolist(),
        "cdf_after": (np.cumsum(after_hist) / equalized.size).tolist(),
        "stats": {
            "vector_length": int(final.size), "mean": float(final.mean()), "std": float(final.std()),
            "min": float(final.min()), "max": float(final.max()),
            "gray_std_before": float(gray.std()), "gray_std_after": float(equalized.std()),
        },
        "prep": config,
        "box": {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                "width": box[2] - box[0], "height": box[3] - box[1]},
    }


def split_preview(config: dict[str, Any] | None = None) -> dict[str, Any]:
    split = _validate_split(config or SPLIT)
    labels = get_detection_dataframe().subject.to_numpy(dtype=np.int64)
    roles = make_split(labels, **split)
    role_codes = np.array([{"unknown": 0, "train": 1, "test": 2}[role] for role in roles], dtype=int).reshape(50, 15)
    counts = {"train": int((roles == "train").sum()),
              "known_test": int((roles == "test").sum()),
              "unknown_test": int((roles == "unknown").sum())}
    return {"split": split, "counts": counts,
            "role_matrix": role_codes.tolist(),
            "role_legend": {"unknown": 0, "train": 1, "test": 2}}
