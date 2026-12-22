"""
Shared utilities for the Human Activity Classification project (Standing vs Walking).

Provides:
- Project paths & hyperparameters
- Deterministic, leakage-free train/validation split creation & loading
- Consistent MobileNetV2 image preprocessing
- OpenCV HOG + NMS person detection with graceful fallback handling
- Prediction smoothing for stable real-time video inference
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Project Constants & Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = RESULTS_DIR / "splits"

MODEL_PATH = MODELS_DIR / "human_activity_model.keras"
SPLIT_MANIFEST_PATH = SPLITS_DIR / "split_manifest.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"
REPORT_PATH = RESULTS_DIR / "classification_report.txt"
HISTORY_PATH = RESULTS_DIR / "training_history.json"

ACCURACY_PLOT_PATH = RESULTS_DIR / "accuracy.png"
LOSS_PLOT_PATH = RESULTS_DIR / "loss.png"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
SAMPLE_PREDICTIONS_PATH = RESULTS_DIR / "sample_predictions.png"

# Alphabetical order matches Keras image_dataset_from_directory convention
CLASS_NAMES: Tuple[str, str] = ("standing", "walking")
CLASS_LABELS_DISPLAY: Tuple[str, str] = ("STANDING", "WALKING")
IMAGE_SIZE: Tuple[int, int] = (224, 224)
VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_project_dirs() -> None:
    """Create required output directories if they do not exist."""
    for directory in (
        DATASET_DIR / "standing",
        DATASET_DIR / "walking",
        MODELS_DIR,
        RESULTS_DIR,
        SPLITS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Deterministic, Leakage-Free Dataset Splitting
# ---------------------------------------------------------------------------
def discover_dataset_images(dataset_dir: Path = DATASET_DIR) -> Tuple[List[str], List[int]]:
    """
    Scan dataset_dir/standing and dataset_dir/walking and return relative paths
    (relative to PROJECT_ROOT) along with integer class labels (0=standing, 1=walking).
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found at '{dataset_dir}'.\n"
            "Run 'python download_dataset.py' to download a real dataset or "
            "populate dataset/standing/ and dataset/walking/ manually."
        )

    rel_paths: List[str] = []
    labels: List[int] = []
    missing_classes: List[str] = []

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            missing_classes.append(str(class_dir))
            continue

        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
        )
        for img_path in files:
            try:
                rel_paths.append(img_path.resolve().relative_to(PROJECT_ROOT).as_posix())
            except ValueError:
                rel_paths.append(str(img_path.resolve()))
            labels.append(label_idx)

    if missing_classes:
        raise FileNotFoundError(
            "Missing class folder(s): "
            + ", ".join(missing_classes)
            + "\nExpected dataset/standing/ and dataset/walking/."
        )

    if not rel_paths:
        raise ValueError(
            f"No valid images ({', '.join(sorted(VALID_IMAGE_EXTS))}) found in '{dataset_dir}'.\n"
            "Run 'python download_dataset.py' or add images to dataset/standing/ and dataset/walking/."
        )

    counts = {CLASS_NAMES[i]: labels.count(i) for i in range(len(CLASS_NAMES))}
    if any(c < 2 for c in counts.values()):
        raise ValueError(
            f"Each class requires at least 2 images for stratified splitting. Found: {counts}"
        )

    return rel_paths, labels


def _compute_file_md5(path: Path) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_or_load_split(
    dataset_dir: Path = DATASET_DIR,
    manifest_path: Path = SPLIT_MANIFEST_PATH,
    val_ratio: float = 0.2,
    seed: int = 42,
    force_resplit: bool = False,
) -> Dict:
    """
    Create a stratified 80/20 train/validation split and save it to a JSON manifest.
    Also verifies zero exact-file duplicates (by MD5 hash) between train and val
    to guarantee no data leakage.

    Reuses the existing manifest if it matches the current dataset and force_resplit=False.
    """
    current_paths, current_labels = discover_dataset_images(dataset_dir)
    current_set = set(zip(current_paths, current_labels))

    if manifest_path.exists() and not force_resplit:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            existing_train = [(x["path"], x["label"]) for x in manifest["train"]]
            existing_val = [(x["path"], x["label"]) for x in manifest["val"]]
            if (
                set(existing_train + existing_val) == current_set
                and abs(manifest.get("val_ratio", val_ratio) - val_ratio) < 1e-6
                and manifest.get("seed", seed) == seed
            ):
                return manifest
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Deduplicate identical image hashes across the dataset before splitting
    seen_hashes: Dict[str, str] = {}
    unique_paths: List[str] = []
    unique_labels: List[int] = []
    skipped_dupes = 0

    for rel_path, label in zip(current_paths, current_labels):
        abs_path = Path(rel_path) if os.path.isabs(rel_path) else PROJECT_ROOT / rel_path
        digest = _compute_file_md5(abs_path)
        if digest in seen_hashes:
            skipped_dupes += 1
            continue
        seen_hashes[digest] = rel_path
        unique_paths.append(rel_path)
        unique_labels.append(label)

    if skipped_dupes > 0:
        print(f"[INFO] Excluded {skipped_dupes} exact duplicate image(s) before splitting to prevent data leakage.")

    train_p, val_p, train_y, val_y = train_test_split(
        unique_paths,
        unique_labels,
        test_size=val_ratio,
        random_state=seed,
        stratify=unique_labels,
    )

    # Sanity check: ensure disjoint paths and disjoint content hashes
    train_hashes = {
        _compute_file_md5(Path(p) if os.path.isabs(p) else PROJECT_ROOT / p) for p in train_p
    }
    val_hashes = {
        _compute_file_md5(Path(p) if os.path.isabs(p) else PROJECT_ROOT / p) for p in val_p
    }
    assert len(set(train_p).intersection(set(val_p))) == 0, "Path leakage detected between train and val!"
    assert len(train_hashes.intersection(val_hashes)) == 0, "Hash leakage detected between train and val!"

    manifest = {
        "class_names": list(CLASS_NAMES),
        "val_ratio": val_ratio,
        "seed": seed,
        "skipped_duplicates": skipped_dupes,
        "train": [{"path": p, "label": int(y)} for p, y in zip(train_p, train_y)],
        "val": [{"path": p, "label": int(y)} for p, y in zip(val_p, val_y)],
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def resolve_manifest_path(entry_path: str) -> Path:
    """Resolve a manifest entry path back to an absolute Path."""
    p = Path(entry_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ---------------------------------------------------------------------------
# Image Loading & Preprocessing
# ---------------------------------------------------------------------------
def load_and_preprocess_bgr(
    bgr_image: np.ndarray,
    image_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """
    Convert an OpenCV BGR image crop into a float32 RGB batch tensor
    with shape (1, H, W, 3) in range [0, 255].
    Note: The saved Keras model applies MobileNetV2 [-1, 1] rescaling internally
    via its built-in Rescaling layer so train/eval/inference share one contract.
    """
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, image_size, interpolation=cv2.INTER_LINEAR)
    return np.expand_dims(resized.astype(np.float32), axis=0)


def load_image_rgb(path: Path, image_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Read an image from disk as an RGB uint8 numpy array resized to image_size."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, image_size, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Person Detection (OpenCV HOG + Non-Maximum Suppression)
# ---------------------------------------------------------------------------
class PersonDetector:
    """
    Lightweight, dependency-free person detector built on OpenCV's pretrained
    HOGDescriptor + default SVM people detector with Non-Maximum Suppression (NMS).
    """

    def __init__(
        self,
        win_stride: Tuple[int, int] = (4, 4),
        padding: Tuple[int, int] = (8, 8),
        scale: float = 1.05,
        hit_threshold: float = 0.0,
        score_threshold: float = 0.35,
        nms_iou_threshold: float = 0.45,
        max_width: int = 640,
    ) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.win_stride = win_stride
        self.padding = padding
        self.scale = scale
        self.hit_threshold = hit_threshold
        self.score_threshold = score_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_width = max_width

    @staticmethod
    def _nms(
        boxes: List[Tuple[int, int, int, int]],
        scores: List[float],
        iou_threshold: float,
    ) -> List[int]:
        if not boxes:
            return []
        rects = np.array(boxes, dtype=np.float32)
        x1 = rects[:, 0]
        y1 = rects[:, 1]
        x2 = rects[:, 0] + rects[:, 2]
        y2 = rects[:, 1] + rects[:, 3]
        areas = rects[:, 2] * rects[:, 3]
        order = np.argsort(scores)[::-1]

        keep: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        return keep

    def detect(self, bgr_frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect persons in a BGR frame.
        Returns list of (x, y, w, h, confidence_score) in original frame coordinates.
        """
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        orig_h, orig_w = bgr_frame.shape[:2]
        scale_factor = 1.0
        work_frame = bgr_frame

        if orig_w > self.max_width:
            scale_factor = self.max_width / float(orig_w)
            new_h = max(128, int(orig_h * scale_factor))
            work_frame = cv2.resize(bgr_frame, (self.max_width, new_h), interpolation=cv2.INTER_AREA)

        # HOG requires minimum image dimensions (64x128)
        wh, ww = work_frame.shape[:2]
        if ww < 64 or wh < 128:
            return []

        rects, weights = self.hog.detectMultiScale(
            work_frame,
            hitThreshold=self.hit_threshold,
            winStride=self.win_stride,
            padding=self.padding,
            scale=self.scale,
        )

        if len(rects) == 0:
            return []

        raw_boxes: List[Tuple[int, int, int, int]] = []
        raw_scores: List[float] = []
        inv_scale = 1.0 / scale_factor

        for (x, y, w, h), weight in zip(rects, np.array(weights).reshape(-1)):
            score = float(weight)
            if score < self.score_threshold:
                continue
            # Slight inward shrink? HOG boxes include a small background margin around the person.
            pad_x = int(0.08 * w)
            pad_y = int(0.06 * h)
            bx = max(0, int((x + pad_x) * inv_scale))
            by = max(0, int((y + pad_y) * inv_scale))
            bw = min(orig_w - bx, int((w - 2 * pad_x) * inv_scale))
            bh = min(orig_h - by, int((h - 2 * pad_y) * inv_scale))
            if bw >= 30 and bh >= 60:
                raw_boxes.append((bx, by, bw, bh))
                raw_scores.append(score)

        keep_indices = self._nms(raw_boxes, raw_scores, self.nms_iou_threshold)
        results = [
            (*raw_boxes[i], raw_scores[i])
            for i in keep_indices
        ]
        # Sort by box area descending (primary/closest person first)
        results.sort(key=lambda b: b[2] * b[3], reverse=True)
        return results


def crop_with_padding(
    bgr_frame: np.ndarray,
    box: Tuple[int, int, int, int],
    pad_ratio: float = 0.05,
) -> np.ndarray:
    """Safely crop a bounding box (x, y, w, h) with optional relative padding."""
    x, y, w, h = box
    frame_h, frame_w = bgr_frame.shape[:2]
    px = int(w * pad_ratio)
    py = int(h * pad_ratio)
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(frame_w, x + w + px)
    y2 = min(frame_h, y + h + py)
    return bgr_frame[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# Temporal Probability Smoothing for Video Streams
# ---------------------------------------------------------------------------
class PredictionSmoother:
    """Exponential/moving-average smoother over recent binary probabilities."""

    def __init__(self, window_size: int = 8) -> None:
        self.window: Deque[float] = deque(maxlen=max(1, window_size))

    def update(self, prob_walking: float) -> Tuple[str, float, float]:
        """
        Add latest P(walking) and return:
        (display_label, confidence_pct, smoothed_prob_walking).
        """
        self.window.append(float(np.clip(prob_walking, 0.0, 1.0)))
        avg_p = float(np.mean(self.window))
        if avg_p >= 0.5:
            return "WALKING", avg_p * 100.0, avg_p
        return "STANDING", (1.0 - avg_p) * 100.0, avg_p

    def reset(self) -> None:
        self.window.clear()


def draw_prediction_overlay(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    label: str,
    confidence_pct: float,
    thickness: int = 2,
) -> np.ndarray:
    """Draw a clean bounding box and pill label with confidence on a BGR frame."""
    x, y, w, h = box
    # Emerald green for STANDING, vibrant orange/amber for WALKING
    color = (46, 204, 113) if label == "STANDING" else (0, 152, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    text = f"{label}: {confidence_pct:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(0.85, frame.shape[1] / 950.0))
    text_thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)

    pill_y1 = max(0, y - th - baseline - 12)
    pill_y2 = pill_y1 + th + baseline + 10
    pill_x2 = min(frame.shape[1], x + tw + 14)

    cv2.rectangle(frame, (x, pill_y1), (pill_x2, pill_y2), color, -1)
    cv2.putText(
        frame,
        text,
        (x + 7, pill_y2 - baseline - 4),
        font,
        font_scale,
        (15, 15, 15),
        text_thickness,
        cv2.LINE_AA,
    )
    return frame


def load_metrics_if_available() -> Optional[Dict]:
    """Load saved evaluation metrics JSON if evaluate.py has been run."""
    if not METRICS_PATH.exists():
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
