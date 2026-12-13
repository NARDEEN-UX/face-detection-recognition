"""Application paths and constants shared by the API phases."""

from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
DATASET_ROOT = (REPO_ROOT / "face_detection_dataset").resolve()
LABEL_DIR = DATASET_ROOT / "labels"
FULL_IMAGE_DIR = DATASET_ROOT / "gt_db"
CROP_IMAGE_DIR = DATASET_ROOT / "cropped_faces"
PHASE2_DATASET_PATH = DATASET_ROOT / "phase2_dataset.npz"
PCA_ARTIFACT_PATH = DATASET_ROOT / "phase3_pca.npz"
AUTO_DETECTION_CACHE_PATH = DATASET_ROOT / "auto_hybrid_detection_cache.npz"
BENCHMARK_CACHE_PATH = BACKEND_DIR / "benchmark_cache.json"
AI_MODELS_DIR = REPO_ROOT / "AI_models"
PCA_COMPONENT_COUNT = 40
PHASE2_NPZ_PATH = PHASE2_DATASET_PATH
PHASE3_NPZ_PATH = PCA_ARTIFACT_PATH

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
IMAGES_PER_SUBJECT = 15

HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = 60
HAAR_EQUALIZE = True
HAAR_WIDTH_SCALE = 0.90
HAAR_HEIGHT_STRETCH = 1.40
HAAR_VERTICAL_SHIFT = -0.05

MIN_IOU = 0.3
FALLBACK_TO_GT = True
DEFAULT_DETECTOR = "auto"

# These are the notebook's final Phase 2 controls.  The saved artifact keeps
# the exact configuration used when it was generated; custom API requests can
# rebuild an in-memory dataset with any of these fields overridden.
PREP = {
    "margin": 0.0,
    "width": 64,
    "height": 96,
    "he": "global",
    "clip": 2.0,
    "tile": 4,
    "blur": 0.0,
    "mask": True,
    "mask_scale": 1.0,
    "norm": "zscore",
}

SPLIT = {"n_unknown": 10, "n_train": 10, "seed": 0, "mode": "random"}
K_FINAL = PCA_COMPONENT_COUNT
SKIP_FINAL = 0

SKIN_PARAMS = {
    "cr_min": 133,
    "cr_max": 173,
    "cb_min": 77,
    "cb_max": 127,
    "y_min": 80,
    "open_k": 3,
    "close_k": 7,
    "fill_holes": True,
    "scale": 0.25,
    "min_area": 0.01,
    "max_area": 0.5,
    "ar_min": 0.9,
    "ar_max": 2.0,
    "min_fill": 0.5,
    "center_w": 1.0,
}


def dataset_accessible() -> bool:
    """Return whether the expected dataset directories are readable."""

    return all(path.is_dir() for path in (LABEL_DIR, FULL_IMAGE_DIR, CROP_IMAGE_DIR))
