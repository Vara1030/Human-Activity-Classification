"""
Streamlit Web Interface for Human Activity Classification (Standing vs Walking).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

from utils import (
    ACCURACY_PLOT_PATH,
    CONFUSION_MATRIX_PATH,
    IMAGE_SIZE,
    LOSS_PLOT_PATH,
    MODEL_PATH,
    PersonDetector,
    PredictionSmoother,
    SAMPLE_PREDICTIONS_PATH,
    crop_with_padding,
    draw_prediction_overlay,
    load_metrics_if_available,
)

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Human Activity Classification | Standing vs Walking",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            padding: 1.2rem 1.6rem;
            border-radius: 14px;
            background: linear-gradient(120deg, #0f172a 0%, #1e3a5f 60%, #0f766e 100%);
            color: #f8fafc;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.98rem;
        }
        .pred-card {
            border-radius: 12px;
            padding: 1rem 1.25rem;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading MobileNetV2 activity model...")
def load_activity_model() -> keras.Model | None:
    if not MODEL_PATH.exists():
        return None
    model = keras.models.load_model(MODEL_PATH)
    _ = model(np.zeros((1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32), training=False)
    return model


@st.cache_resource
def get_person_detector(score_threshold: float) -> PersonDetector:
    return PersonDetector(score_threshold=score_threshold)


def preprocess_crop(bgr_crop: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32)


def classify_frame(
    frame_bgr: np.ndarray,
    model: keras.Model,
    detector: PersonDetector,
    require_person_box: bool = True,
) -> Tuple[np.ndarray, List[dict]]:
    annotated = frame_bgr.copy()
    boxes = detector.detect(frame_bgr)
    results: List[dict] = []

    if boxes:
        crops = [crop_with_padding(frame_bgr, (x, y, w, h)) for (x, y, w, h, _) in boxes]
        batch = np.stack([preprocess_crop(c) for c in crops], axis=0)
        probs = model(batch, training=False).numpy().reshape(-1)

        for (x, y, w, h, det_score), p_walk in zip(boxes, probs):
            p_walk = float(p_walk)
            label = "WALKING" if p_walk >= 0.5 else "STANDING"
            conf = (p_walk if label == "WALKING" else 1.0 - p_walk) * 100.0
            draw_prediction_overlay(annotated, (x, y, w, h), label, conf)
            results.append(
                {
                    "label": label,
                    "confidence": conf,
                    "prob_walking": p_walk,
                    "prob_standing": 1.0 - p_walk,
                    "box": (x, y, w, h),
                    "detector_score": float(det_score),
                }
            )
    elif not require_person_box:
        batch = np.expand_dims(preprocess_crop(frame_bgr), axis=0)
        p_walk = float(model(batch, training=False).numpy().reshape(-1)[0])
        label = "WALKING" if p_walk >= 0.5 else "STANDING"
        conf = (p_walk if label == "WALKING" else 1.0 - p_walk) * 100.0
        results.append(
            {
                "label": label,
                "confidence": conf,
                "prob_walking": p_walk,
                "prob_standing": 1.0 - p_walk,
                "box": None,
                "detector_score": None,
            }
        )

    return annotated, results


def render_prediction_cards(results: List[dict]) -> None:
    if not results:
        st.warning("No person was detected in the frame. Try a clearer full-body photo or lower the HOG threshold in the sidebar.")
        return

    for idx, res in enumerate(results, start=1):
        badge = "🚶" if res["label"] == "WALKING" else "🧍"
        color = "#f97316" if res["label"] == "WALKING" else "#10b981"
        note = "Detected via HOG Person Detector" if res["box"] is not None else "Classified full cropped image (person box not triggered)"
        st.markdown(
            f"""
            <div class="pred-card" style="border-left: 5px solid {color};">
                <div style="font-size: 0.85rem; opacity: 0.75;">Person #{idx} &middot; {note}</div>
                <div style="font-size: 1.55rem; font-weight: 700; color: {color}; margin: 0.15rem 0;">
                    {badge} {res['label']}
                </div>
                <div style="font-size: 1rem;">Confidence: <strong>{res['confidence']:.2f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        col1.metric("P(Standing)", f"{res['prob_standing'] * 100:.1f}%")
        col2.metric("P(Walking)", f"{res['prob_walking'] * 100:.1f}%")
        st.progress(min(max(res["prob_walking"], 0.0), 1.0), text="0% Standing  ⟶  100% Walking")


def main() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>Human Activity Classification: Standing vs Walking</h1>
            <p>MobileNetV2 Transfer Learning &bull; OpenCV HOG Person Detection &bull; Merina AI/ML Internship Assessment</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model = load_activity_model()
    if model is None:
        st.error(
            f"Trained model not found at `{MODEL_PATH}`. "
            "Please run `python train.py` and `python evaluate.py` first."
        )
        st.stop()

    # Sidebar settings
    st.sidebar.header("Inference Settings")
    hog_thresh = st.sidebar.slider(
        "HOG Person Detection Threshold",
        min_value=0.0,
        max_value=1.5,
        value=0.35,
        step=0.05,
        help="Lower values detect more people (may add false positives); higher values are stricter.",
    )
    fallback_full_image = st.sidebar.checkbox(
        "Fallback to full image if HOG misses a close-up person",
        value=False,
        help="Keep unchecked to strictly avoid classifying backgrounds without a detected person.",
    )
    detector = get_person_detector(hog_thresh)

    metrics = load_metrics_if_available()
    if metrics:
        st.sidebar.markdown("---")
        st.sidebar.subheader("Validation Summary")
        st.sidebar.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        st.sidebar.metric("Weighted F1", f"{metrics['f1_weighted'] * 100:.2f}%")
        st.sidebar.caption(f"Evaluated on {metrics['val_count']} held-out images.")

    tab_img, tab_vid, tab_cam, tab_perf = st.tabs(
        ["📷 Upload Image", "🎬 Upload Video", "📹 Live Webcam", "📊 Model Performance"]
    )

    # ---- TAB 1: UPLOAD IMAGE ----
    with tab_img:
        uploaded_img = st.file_uploader(
            "Upload a photo containing a person (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if uploaded_img is not None:
            pil_img = Image.open(uploaded_img).convert("RGB")
            frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            with st.spinner("Detecting person and classifying activity..."):
                annotated_bgr, results = classify_frame(
                    frame_bgr, model, detector, require_person_box=not fallback_full_image
                )

            c1, c2 = st.columns([1.35, 1])
            with c1:
                st.image(
                    cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                    caption="Detection & Activity Classification Result",
                    width="stretch",
                )
            with c2:
                st.subheader("Prediction")
                render_prediction_cards(results)

    # ---- TAB 2: UPLOAD VIDEO ----
    with tab_vid:
        uploaded_vid = st.file_uploader(
            "Upload a short video clip (MP4, AVI, MOV)",
            type=["mp4", "avi", "mov", "mkv"],
        )
        frame_step = st.slider("Analyze every Nth frame (faster preview)", 1, 10, 3)

        if uploaded_vid is not None and st.button("Process Video", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_vid.name).suffix) as tmp_in:
                tmp_in.write(uploaded_vid.read())
                tmp_in_path = tmp_in.name

            cap = cv2.VideoCapture(tmp_in_path)
            if not cap.isOpened():
                st.error("Failed to open uploaded video.")
                os.unlink(tmp_in_path)
            else:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                progress = st.progress(0.0, text="Processing video frames...")
                frame_slot = st.empty()
                stats_slot = st.empty()

                smoother = PredictionSmoother(window_size=6)
                counts = {"STANDING": 0, "WALKING": 0}
                idx = 0

                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        idx += 1
                        if idx % frame_step != 0 and idx != 1:
                            continue

                        boxes = detector.detect(frame)
                        annotated = frame.copy()
                        if boxes:
                            crops = [crop_with_padding(frame, (x, y, w, h)) for (x, y, w, h, _) in boxes]
                            batch = np.stack([preprocess_crop(c) for c in crops], axis=0)
                            probs = model(batch, training=False).numpy().reshape(-1)
                            for i, ((x, y, w, h, _), p_walk) in enumerate(zip(boxes, probs)):
                                if i == 0:
                                    label, conf, _ = smoother.update(float(p_walk))
                                else:
                                    label = "WALKING" if float(p_walk) >= 0.5 else "STANDING"
                                    conf = (float(p_walk) if label == "WALKING" else 1.0 - float(p_walk)) * 100.0
                                draw_prediction_overlay(annotated, (x, y, w, h), label, conf)
                                counts[label] += 1

                        frame_slot.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            caption=f"Frame {idx}" + (f" / {total_frames}" if total_frames > 0 else ""),
                            width="stretch",
                        )
                        if total_frames > 0:
                            progress.progress(min(idx / total_frames, 1.0), text=f"Processing frame {idx}/{total_frames}")
                finally:
                    cap.release()
                    if os.path.exists(tmp_in_path):
                        os.unlink(tmp_in_path)

                progress.empty()
                st.success("Video processing complete.")
                c1, c2 = stats_slot.columns(2)
                c1.metric("STANDING detections", counts["STANDING"])
                c2.metric("WALKING detections", counts["WALKING"])

    # ---- TAB 3: LIVE WEBCAM ----
    with tab_cam:
        st.subheader("Live Webcam Classification")
        st.caption(
            "Start the webcam stream directly inside Streamlit, or run `python webcam_inference.py` "
            "for lowest-latency OpenCV window inference (press Q to quit)."
        )
        cam_idx = st.number_input("Webcam Device Index", min_value=0, max_value=5, value=0, step=1)

        if "webcam_running" not in st.session_state:
            st.session_state.webcam_running = False

        b1, b2 = st.columns(2)
        if b1.button("Start Webcam", type="primary"):
            st.session_state.webcam_running = True
        if b2.button("Stop Webcam"):
            st.session_state.webcam_running = False

        cam_frame_slot = st.empty()
        cam_info_slot = st.empty()

        if st.session_state.webcam_running:
            cap = cv2.VideoCapture(int(cam_idx), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(cam_idx))
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(int(cam_idx))

            if not cap.isOpened():
                st.error(
                    f"Unable to open webcam index {cam_idx}. "
                    "Ensure a camera is connected and not used by another application."
                )
                st.session_state.webcam_running = False
            else:
                smoother = PredictionSmoother(window_size=6)
                try:
                    for _ in range(600):  # Bounded session loop; user can click Stop anytime
                        if not st.session_state.webcam_running:
                            break
                        ret, frame = cap.read()
                        if not ret:
                            cam_info_slot.warning("Waiting for webcam frame...")
                            time.sleep(0.05)
                            continue
                        boxes = detector.detect(frame)
                        annotated = frame.copy()
                        if boxes:
                            crops = [crop_with_padding(frame, (x, y, w, h)) for (x, y, w, h, _) in boxes]
                            batch = np.stack([preprocess_crop(c) for c in crops], axis=0)
                            probs = model(batch, training=False).numpy().reshape(-1)
                            label, conf, _ = smoother.update(float(probs[0]))
                            x, y, w, h, _ = boxes[0]
                            draw_prediction_overlay(annotated, (x, y, w, h), label, conf)
                            for bx, by, bw, bh, _ in boxes[1:]:
                                draw_prediction_overlay(annotated, (bx, by, bw, bh), label, conf)
                            cam_info_slot.info(f"Detected: **{label}** ({conf:.1f}% confidence)")
                        else:
                            smoother.reset()
                            cam_info_slot.warning("No person detected in frame.")
                        cam_frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
                finally:
                    cap.release()

    # ---- TAB 4: MODEL PERFORMANCE ----
    with tab_perf:
        st.subheader("Held-Out Validation Performance")
        if metrics is None:
            st.warning("Evaluation metrics not found yet. Run `python evaluate.py` to generate them.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Validation Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
            m2.metric("Weighted Precision", f"{metrics['precision_weighted'] * 100:.2f}%")
            m3.metric("Weighted Recall", f"{metrics['recall_weighted'] * 100:.2f}%")
            m4.metric("Weighted F1-Score", f"{metrics['f1_weighted'] * 100:.2f}%")

            if metrics.get("roc_auc") is not None:
                st.caption(
                    f"ROC-AUC: **{metrics['roc_auc']:.4f}** | "
                    f"Dataset Split: **{metrics['train_count']} train / {metrics['val_count']} validation** "
                    f"(standing={metrics['val_standing_count']}, walking={metrics['val_walking_count']} in val)"
                )

            c_left, c_right = st.columns(2)
            if ACCURACY_PLOT_PATH.exists():
                c_left.image(str(ACCURACY_PLOT_PATH), caption="Training vs Validation Accuracy", width="stretch")
            if LOSS_PLOT_PATH.exists():
                c_right.image(str(LOSS_PLOT_PATH), caption="Training vs Validation Loss", width="stretch")

            c_cm, c_tbl = st.columns([1.05, 1])
            if CONFUSION_MATRIX_PATH.exists():
                c_cm.image(str(CONFUSION_MATRIX_PATH), caption="Confusion Matrix", width="stretch")
            with c_tbl:
                st.markdown("#### Per-Class Metrics")
                rows = []
                for cls_name, vals in metrics["per_class"].items():
                    rows.append(
                        {
                            "Class": cls_name.upper(),
                            "Precision": f"{vals['precision'] * 100:.2f}%",
                            "Recall": f"{vals['recall'] * 100:.2f}%",
                            "F1-Score": f"{vals['f1_score'] * 100:.2f}%",
                            "Support": vals["support"],
                        }
                    )
                st.table(rows)

            if SAMPLE_PREDICTIONS_PATH.exists():
                st.image(
                    str(SAMPLE_PREDICTIONS_PATH),
                    caption="Sample Predictions on Held-Out Validation Images",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
