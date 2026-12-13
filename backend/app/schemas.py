"""Pydantic models shared by the API phases."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel


class DetectionMethod(str, Enum):
    haar_calibrated = "haar_calibrated"
    haar_raw = "haar_raw"
    skin = "skin"
    auto = "auto"


class BoxResponse(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int


class DetectionResponse(BaseModel):
    found: bool
    method_used: str
    is_grayscale: bool
    inference_ms: float
    box: BoxResponse | None
    annotated_image_base64: str
    cropped_face_base64: str | None
    skin_mask_base64: str | None = None
    cleaned_mask_base64: str | None = None


class ImageRecognitionDetails(BaseModel):
    status: Literal["no_face", "accepted", "rejected"]
    predicted_label: int | None
    nearest_label: int | None
    minimum_distance: float | None
    threshold: float | None
    known: bool | None
    score: float | None = None
    model_id: str | None = None
    model_type: str | None = None


class ImageRecognitionResponse(BaseModel):
    found: bool
    method_used: str
    inference_ms: float
    box: BoxResponse | None
    cropped_face_base64: str | None
    recognition: ImageRecognitionDetails


class HealthResponse(BaseModel):
    status: str
    dataset_accessible: bool


class SampleResponse(BaseModel):
    subject: int
    img_no: int
    lab_no: int
    gt_box: dict[str, int]
    full_path: str
    crop_path: str
    image_size: dict[str, int]
    image_base64: str
    official_crop_base64: str | None = None
    annotated_image_base64: str | None = None
    detection: dict[str, Any] | None = None


class SubjectImageResponse(BaseModel):
    subject: int
    img_no: int
    lab_no: int
    gt_box: dict[str, int]
    full_path: str
    crop_path: str
    thumbnail_base64: str
    official_crop_base64: str | None = None
    annotated_image_base64: str | None = None
    detection: dict[str, Any] | None = None


class SubjectResponse(BaseModel):
    subject: int
    images: list[SubjectImageResponse]


class Phase2Prep(BaseModel):
    margin: float = 0.0
    width: int = 64
    height: int = 96
    he: str = "clahe"
    clip: float = 2.0
    tile: int = 4
    blur: float = 0.0
    mask: bool = True
    mask_scale: float = 1.0
    norm: str = "scale01"


class Phase2Split(BaseModel):
    n_unknown: int = 10
    n_train: int = 10
    seed: int = 0
    mode: str = "random"


class Phase2PreviewRequest(Phase2Prep):
    subject: int | None = None
    img_no: int | None = None


class Phase2SplitPreviewRequest(Phase2Split):
    pass


class Phase3ReconstructRequest(BaseModel):
    dataset_split: str = "train"
    index: int = 0
    k: int = 40
    skip: int = 0


class Phase2SummaryResponse(BaseModel):
    prep: dict[str, Any]
    split: dict[str, Any]
    counts: dict[str, int]
    summary: dict[str, dict[str, float | int]]
    train_mean_face: str
    random_faces: list[str]
    random_face_labels: list[str] = []


class Phase3SummaryResponse(BaseModel):
    n_train: int
    pixel_dim: int
    total_eigenfaces: int
    k_final: int
    skip_final: int
    variance_kept_pct: float
    k90: int
    k95: int
    k99: int
    k_best: int
    svd_verification: dict[str, float | int]
    mean_face: str
