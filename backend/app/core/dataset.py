"""Georgia Tech face-detection dataset parsing and sample helpers."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from app.config import CROP_IMAGE_DIR, FULL_IMAGE_DIR, LABEL_DIR


LABEL_PATTERN = re.compile(r"lab(\d+)$", re.IGNORECASE)


def _parse_label(path: Path) -> dict[str, int]:
    match = LABEL_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Not a Georgia Tech label file: {path.name}")
    parts = path.read_text(encoding="utf-8").split()
    if len(parts) < 5:
        raise ValueError(f"Malformed label file: {path}")
    return {
        "lab_no": int(match.group(1)),
        "subject": int(parts[4].lstrip("sS")),
        "x1": int(parts[0]),
        "y1": int(parts[1]),
        "x2": int(parts[2]),
        "y2": int(parts[3]),
    }


@lru_cache(maxsize=1)
def load_ground_truth() -> pd.DataFrame:
    """Parse every label and map it to its full image and supplied crop.

    The label numbering has a stride of 20, so image numbers are assigned by
    sorted label order within each subject, exactly as in the reference notebook.
    """

    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {LABEL_DIR}")

    rows = [_parse_label(path) for path in sorted(LABEL_DIR.iterdir()) if LABEL_PATTERN.fullmatch(path.name)]
    frame = pd.DataFrame(rows).sort_values(["subject", "lab_no"]).reset_index(drop=True)
    if frame.empty:
        raise RuntimeError(f"No lab<number> files found in {LABEL_DIR}")

    frame["img_no"] = frame.groupby("subject").cumcount() + 1
    frame["full_path"] = frame.apply(
        lambda row: FULL_IMAGE_DIR / f"s{int(row.subject):02d}" / f"{int(row.img_no):02d}.jpg", axis=1
    )
    frame["crop_path"] = frame.apply(
        lambda row: CROP_IMAGE_DIR / f"s{int(row.subject):02d}_{int(row.img_no):02d}.jpg", axis=1
    )
    frame["box_w"] = frame["x2"] - frame["x1"] + 1
    frame["box_h"] = frame["y2"] - frame["y1"] + 1
    return frame


def clear_dataset_cache() -> None:
    load_ground_truth.cache_clear()


def dataset_summary() -> dict[str, Any]:
    """Return summary values suitable for the frontend."""

    frame = load_ground_truth()
    counts = frame.groupby("subject").size()
    stats = {
        "width": {
            "min": int(frame.box_w.min()),
            "max": int(frame.box_w.max()),
            "mean": float(frame.box_w.mean()),
        },
        "height": {
            "min": int(frame.box_h.min()),
            "max": int(frame.box_h.max()),
            "mean": float(frame.box_h.mean()),
        },
    }
    return {
        "total_images": int(len(frame)),
        "subjects": int(frame.subject.nunique()),
        "images_per_subject": int(counts.iloc[0]) if counts.nunique() == 1 else {str(k): int(v) for k, v in counts.items()},
        "subject_ids": [int(value) for value in sorted(frame.subject.unique())],
        "gt_box_stats": stats,
        "missing_full_images": int((~frame.full_path.map(Path.exists)).sum()),
        "missing_cropped_images": int((~frame.crop_path.map(Path.exists)).sum()),
    }


def get_sample(subject: int, img_no: int) -> dict[str, Any]:
    frame = load_ground_truth()
    rows = frame[(frame.subject == subject) & (frame.img_no == img_no)]
    if rows.empty:
        raise KeyError(f"Sample s{subject:02d}/{img_no:02d} does not exist")
    row = rows.iloc[0]
    full_path = Path(row.full_path)
    crop_path = Path(row.crop_path)
    with Image.open(full_path) as image:
        image_size = {"width": int(image.width), "height": int(image.height)}
    return {
        "subject": int(row.subject),
        "img_no": int(row.img_no),
        "lab_no": int(row.lab_no),
        "gt_box": {"x1": int(row.x1), "y1": int(row.y1), "x2": int(row.x2), "y2": int(row.y2),
                   "width": int(row.box_w), "height": int(row.box_h)},
        "full_path": str(full_path),
        "crop_path": str(crop_path),
        "image_size": image_size,
    }


def get_subject_samples(subject: int) -> list[dict[str, Any]]:
    """Return metadata for all 15 images belonging to one subject."""

    frame = load_ground_truth()
    rows = frame[frame.subject == subject].sort_values("img_no")
    if rows.empty:
        raise KeyError(f"Subject s{subject:02d} does not exist")
    return [get_sample(subject, int(row.img_no)) for _, row in rows.iterrows()]
