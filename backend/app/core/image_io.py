"""Image decoding helpers shared by upload endpoints."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> NDArray[np.uint8] | None:
    """Read an image from a path, including paths that OpenCV cannot open directly."""

    try:
        contents = Path(path).read_bytes()
    except OSError:
        return None
    if not contents:
        return None
    try:
        return cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), flags)
    except cv2.error:
        return None


def decode_uploaded_image(contents: bytes) -> NDArray[np.uint8]:
    """Decode uploaded image bytes into grayscale or RGB pixels."""

    encoded = np.frombuffer(contents, dtype=np.uint8)
    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError("Uploaded file is not a supported image") from exc
    if image is None:
        raise ValueError("Uploaded file is not a supported image")
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        raise ValueError("Uploaded file is not a supported image")
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    raise ValueError("Uploaded file is not a supported image")
