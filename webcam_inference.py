"""
Real-time Human Activity Classification (Standing vs Walking) using OpenCV.

Features:
- Continuous webcam capture (or video/image file via --source)
- Person detection via OpenCV HOGDescriptor + Non-Maximum Suppression (NMS)
  so background scenes are NOT misclassified as a person
- Crops each detected person and predicts STANDING vs WALKING with MobileNetV2
- Temporal probability smoothing for stable real-time predictions
- Displays bounding box, predicted label, confidence %, and live FPS
- Press 'Q' (or 'ESC') to exit gracefully
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from tensorflow import keras

from utils import (
    IMAGE_SIZE,
    MODEL_PATH,
    PersonDetector,
    PredictionSmoother,
    crop_with_padding,
    draw_prediction_overlay,
)


def _preprocess_crop_for_model(bgr_crop: np.ndarray) -> np.ndarray:
    """
    Convert a BGR OpenCV crop to RGB float32 tensor in range [0, 255]
    matching the input contract of human_activity_model.keras
    (which performs MobileNetV2 [-1, 1] rescaling internally).
    """
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32)


def predict_crops_batch(model: keras.Model, bgr_crops: List[np.ndarray]) -> np.ndarray:
    """Run batched fast inference on a list of BGR person crops, returning P(walking)."""
    if not bgr_crops:
        return np.array([], dtype=np.float32)
    batch = np.stack([_preprocess_crop_for_model(c) for c in bgr_crops], axis=0)
    # Using model(batch, training=False) is noticeably faster than model.predict() in frame loops
    probs = model(batch, training=False).numpy().reshape(-1)
    return probs


def process_image_file(
    model: keras.Model,
    detector: PersonDetector,
    image_path: Path,
    save_output: Optional[Path] = None,
    show_window: bool = True,
) -> Dict:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image file: {image_path}")

    boxes = detector.detect(frame)
    predictions = []

    if boxes:
        crops = [crop_with_padding(frame, (x, y, w, h)) for (x, y, w, h, _) in boxes]
        probs = predict_crops_batch(model, crops)
        for (x, y, w, h, det_score), p_walk in zip(boxes, probs):
            label = "WALKING" if float(p_walk) >= 0.5 else "STANDING"
            conf = (float(p_walk) if label == "WALKING" else 1.0 - float(p_walk)) * 100.0
            draw_prediction_overlay(frame, (x, y, w, h), label, conf)
            predictions.append(
                {"box": (x, y, w, h), "label": label, "confidence": conf, "prob_walking": float(p_walk)}
            )
    else:
        cv2.putText(
            frame,
            "No person detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    if save_output:
        save_output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_output), frame)
        print(f"[INFO] Annotated image saved to: {save_output}")

    if show_window:
        cv2.imshow("Human Activity Classification (Press Q to quit)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return {"annotated_frame": frame, "predictions": predictions}


def run_video_stream(
    source: int | str,
    model_path: Path = MODEL_PATH,
    camera_index: int = 0,
    detect_every: int = 1,
    smooth_window: int = 6,
    score_threshold: float = 0.35,
    save_output: Optional[Path] = None,
    headless: bool = False,
) -> None:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'.\n"
            "Run 'python train.py' first to create models/human_activity_model.keras."
        )

    print(f"[INFO] Loading model: {model_path}")
    model = keras.models.load_model(model_path)
    # Warm up graph once so first frame has no lag spike
    _ = model(np.zeros((1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32), training=False)

    detector = PersonDetector(score_threshold=score_threshold)

    is_image = isinstance(source, str) and Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if is_image:
        process_image_file(model, detector, Path(source), save_output=save_output, show_window=not headless)
        return

    # Open webcam or video file
    if isinstance(source, int):
        # On Windows, CAP_DSHOW is often faster and more reliable; fallback to default if it fails
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source '{source}'.\n"
            "If using a webcam, check that:\n"
            "  1. A camera is connected and not in use by another app (Zoom, Teams, etc.).\n"
            "  2. Windows Camera Privacy permissions allow desktop apps.\n"
            "  3. Try a different index with '--camera 1'."
        )

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    writer: Optional[cv2.VideoWriter] = None
    if save_output:
        save_output.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_output), fourcc, max(1.0, fps_in), (width, height))

    smoother_primary = PredictionSmoother(window_size=smooth_window)
    last_boxes: List[Tuple[int, int, int, int, float]] = []
    last_results: List[Tuple[Tuple[int, int, int, int], str, float]] = []

    frame_idx = 0
    prev_time = time.perf_counter()
    fps_smooth = 0.0
    window_name = "Human Activity Classification - Standing vs Walking (Press Q to Quit)"

    print("[INFO] Starting real-time inference. Press 'Q' in the video window to exit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, int):
                    print("[WARNING] Failed to read frame from webcam. Retrying...")
                    time.sleep(0.05)
                    continue
                break

            frame_idx += 1
            if frame_idx == 1 or frame_idx % max(1, detect_every) == 0:
                boxes = detector.detect(frame)
                last_boxes = boxes
                last_results = []

                if boxes:
                    crops = [crop_with_padding(frame, (x, y, w, h)) for (x, y, w, h, _) in boxes]
                    probs = predict_crops_batch(model, crops)
                    for i, ((x, y, w, h, _), p_walk) in enumerate(zip(boxes, probs)):
                        if i == 0:
                            label, conf, _ = smoother_primary.update(float(p_walk))
                        else:
                            label = "WALKING" if float(p_walk) >= 0.5 else "STANDING"
                            conf = (float(p_walk) if label == "WALKING" else 1.0 - float(p_walk)) * 100.0
                        last_results.append(((x, y, w, h), label, conf))
                else:
                    smoother_primary.reset()

            # Draw latest detections & predictions
            if last_results:
                for box, label, conf in last_results:
                    draw_prediction_overlay(frame, box, label, conf)
            else:
                cv2.putText(
                    frame,
                    "No person detected",
                    (18, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 191, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Calculate live FPS
            now = time.perf_counter()
            dt = max(1e-6, now - prev_time)
            prev_time = now
            fps_inst = 1.0 / dt
            fps_smooth = fps_inst if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * fps_inst)

            # Top-right compact status bar
            status_text = f"FPS: {fps_smooth:.1f} | Persons: {len(last_boxes)} | Press Q to quit"
            cv2.rectangle(frame, (0, frame.shape[0] - 32), (frame.shape[1], frame.shape[0]), (20, 20, 20), -1)
            cv2.putText(
                frame,
                status_text,
                (12, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(frame)

            if not headless:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    print("[INFO] Exit requested by user.")
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[INFO] Output video saved to: {save_output}")
        if not headless:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Standing vs Walking detection using OpenCV HOG + MobileNetV2."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional path to a video or image file. Omit to use webcam.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default 0).")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to trained .keras model.")
    parser.add_argument("--detect-every", type=int, default=1, help="Run person detection every N frames.")
    parser.add_argument("--smooth-window", type=int, default=6, help="Frames to average for stable labels.")
    parser.add_argument("--score-threshold", type=float, default=0.35, help="HOG person detector threshold.")
    parser.add_argument("--save", type=Path, default=None, help="Optional path to save annotated image/video.")
    parser.add_argument("--headless", action="store_true", help="Disable GUI window (useful for batch processing).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source: int | str = args.source if args.source is not None else args.camera
    try:
        run_video_stream(
            source=source,
            model_path=args.model,
            camera_index=args.camera,
            detect_every=args.detect_every,
            smooth_window=args.smooth_window,
            score_threshold=args.score_threshold,
            save_output=args.save,
            headless=args.headless,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"\n[ERROR] {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
