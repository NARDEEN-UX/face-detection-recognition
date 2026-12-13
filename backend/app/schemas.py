"""Pydantic models shared by the Phase 1 API."""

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
