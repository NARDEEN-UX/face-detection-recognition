"""Image decoding helpers shared by upload endpoints."""

import cv2
import numpy as np
from numpy.typing import NDArray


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
