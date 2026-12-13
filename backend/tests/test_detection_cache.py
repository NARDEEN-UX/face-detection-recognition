import os

import cv2
import numpy as np
import pandas as pd

from app.core import preprocess


def test_detection_results_are_reused_until_inputs_or_settings_change(tmp_path, monkeypatch):
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "lab1").write_text("0 0 9 9 1\n", encoding="utf-8")
    image_paths = [tmp_path / "s01.png", tmp_path / "s02.png"]
    image = np.full((10, 10, 3), 80, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    for path in image_paths:
        path.write_bytes(encoded.tobytes())

    source = pd.DataFrame(
        [
            {
                "subject": subject,
                "img_no": 1,
                "x1": 0,
                "y1": 0,
                "x2": 10,
                "y2": 10,
                "full_path": str(path),
                "crop_path": str(path),
            }
            for subject, path in enumerate(image_paths, start=1)
        ]
    )
    detection_calls = []
    monkeypatch.setattr(preprocess, "LABEL_DIR", labels_dir)
    monkeypatch.setattr(preprocess, "AUTO_DETECTION_CACHE_PATH", tmp_path / "detections.npz")
    monkeypatch.setattr(preprocess, "load_ground_truth", lambda: source.copy())
    monkeypatch.setattr(preprocess, "_LABEL_SOURCE_SIGNATURE", None)
    preprocess._get_detection_dataframe.cache_clear()

    def detect(image):
        detection_calls.append(image.shape)
        return (0, 0, 10, 10)

    monkeypatch.setattr(preprocess, "detect_auto", detect)
    first = preprocess.get_detection_dataframe()
    assert len(detection_calls) == 2
    assert preprocess.AUTO_DETECTION_CACHE_PATH.is_file()

    preprocess._get_detection_dataframe.cache_clear()
    def unexpected_detection(image):
        raise AssertionError("cached results should be reused")

    monkeypatch.setattr(preprocess, "detect_auto", unexpected_detection)
    cached = preprocess.get_detection_dataframe()
    pd.testing.assert_frame_equal(cached, first)
    assert len(detection_calls) == 2

    monkeypatch.setattr(preprocess, "MIN_IOU", preprocess.MIN_IOU + 0.1)
    monkeypatch.setattr(preprocess, "detect_auto", detect)
    preprocess.get_detection_dataframe()
    assert len(detection_calls) == 4

    success, changed_image = cv2.imencode(
        ".png", np.full((10, 10, 3), 160, dtype=np.uint8)
    )
    assert success
    image_stat = image_paths[0].stat()
    modified_time = image_stat.st_mtime_ns + 1_000_000_000
    image_paths[0].write_bytes(changed_image.tobytes())
    os.utime(image_paths[0], ns=(image_stat.st_atime_ns, modified_time))
    preprocess.get_detection_dataframe()
    assert len(detection_calls) == 6
