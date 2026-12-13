import cv2
import numpy as np

from app.core.image_io import read_image


def test_read_image_supports_unicode_paths(tmp_path):
    image = np.full((8, 12, 3), (30, 120, 220), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    image_path = tmp_path / "صورة.png"
    image_path.write_bytes(encoded.tobytes())

    decoded = read_image(image_path)

    assert decoded is not None
    assert np.array_equal(decoded, image)
