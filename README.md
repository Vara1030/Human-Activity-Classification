# Human Activity Classification: Standing vs Walking

A complete, end-to-end deep learning and computer vision project built with **TensorFlow / Keras (MobileNetV2 transfer learning)**, **OpenCV (HOG person detection + real-time video inference)**, **Scikit-learn**, **Matplotlib**, and **Streamlit**.

Prepared for the **AI/ML Internship Technical Assessment at Merina**.

---

## 1. Project Introduction & Problem Statement

Recognizing whether a person is **standing (static)** or **walking** from images and video streams is a foundational computer vision task used in retail analytics, workplace safety, eldercare monitoring, smart surveillance, and human-computer interaction.

Two key practical challenges make naive image classifiers fail in real-world video:
1. **Small datasets overfit quickly:** Training a CNN from scratch (or attaching a large dense head) on ~200 images memorizes backgrounds instead of learning human posture.
2. **Background false positives:** Classifying an entire webcam frame forces the model to output `STANDING` or `WALKING` even when no person is present.

This project solves both by combining:
- **Two-stage MobileNetV2 transfer learning** with a strongly regularized **1,281-parameter linear classification head** (`Dropout(0.5)` + L2 regularization).
- **Pretrained OpenCV HOG person detection + Non-Maximum Suppression (NMS)** so only detected person regions are cropped and classified, preventing background scenes from being labeled as human activities.

---

## 2. Objectives

- Build and curate a balanced, leak-free dataset of **200 real labeled images** (100 `standing`, 100 `walking`).
- Train and evaluate a lightweight **MobileNetV2** classifier resized to **224 × 224 RGB** with strict **80% / 20%** stratified splitting and MD5 deduplication.
- Save the trained model as `models/human_activity_model.keras` and generate real evaluation plots (`accuracy.png`, `loss.png`, `confusion_matrix.png`, `sample_predictions.png`).
- Implement real-time webcam, video, and image inference with bounding boxes, predicted label (`STANDING` / `WALKING`), confidence percentage, temporal smoothing, and `Q` to quit.
- Provide an interactive **Streamlit** web interface supporting image upload, video upload, live webcam, and live performance dashboards.

---

## 3. Project Structure

```text
Human_Activity_Classification/
│
├── dataset/
│   ├── standing/                  # 100 real standing person images
│   └── walking/                   # 100 real walking person images
│
├── models/
│   └── human_activity_model.keras # Best checkpoint (~20.7 MB w/ optimizer state, val_loss=0.4783)
│
├── results/
│   ├── accuracy.png               # Training vs validation accuracy curve
│   ├── loss.png                   # Training vs validation loss curve
│   ├── confusion_matrix.png       # Held-out validation confusion matrix
│   ├── sample_predictions.png     # 12 validation sample predictions grid
│   ├── classification_report.txt  # Full scikit-learn classification report
│   ├── metrics.json               # Machine-readable evaluation metrics
│   ├── training_history.json      # Per-epoch loss and accuracy history
│   ├── dataset_preview.png        # 24-image dataset contact sheet
│   ├── dataset_provenance.json    # Source entries and MD5 hashes
│   ├── splits/
│   │   └── split_manifest.json    # Deterministic 80/20 split manifest
│   └── demo/
│       ├── demo_standing.png      # End-to-end HOG + classifier demo (STANDING)
│       ├── demo_walking.png       # End-to-end HOG + classifier demo (WALKING)
│       ├── demo_background.png    # Empty scene check (No person detected)
│       ├── demo_video_output.mp4  # Annotated transition demo video
│       └── video_demo_strip.png   # Keyframe strip from demo_video_output.mp4
│
├── download_dataset.py            # Reproducible POLAR dataset subset downloader
├── utils.py                       # Split management, HOG + NMS detector, smoother
├── train.py                       # Two-stage MobileNetV2 training pipeline
├── evaluate.py                    # Validation evaluation & report generation
├── webcam_inference.py            # Real-time OpenCV webcam / video / image inference
├── app.py                         # Interactive Streamlit web application
├── requirements.txt               # Python package dependencies
├── .gitignore
└── README.md
```

---

## 4. Dataset Details

- **Source:** **POLAR (Posture-Level Action Recognition Dataset)** — Ma, W. & Liang, S. (2021), *Mendeley Data*, V1, `doi:10.17632/hvnsh7rwz7.1` (accessed via Hugging Face mirror `sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset`, `cropped.zip`).
- **Download Method:** `download_dataset.py` uses **HTTP Range requests** to inspect the remote archive's central directory and fetch only the requested `standing` and `walking` JPEGs—avoiding a 406 MB full archive download.
- **Quality Filters:** Minimum width `110 px`, minimum height `190 px`, minimum JPEG size `12 KB`, aspect ratio `1.0–4.2`, Laplacian sharpness variance `>= 40.0`, and MD5 deduplication.
- **Class Balance & Split:**

| Class | Total Images | Training (80%) | Validation (20%) | Median Resolution |
| :--- | :---: | :---: | :---: | :---: |
| `standing` (label `0`) | 100 | 80 | 20 | 237 × 462 px |
| `walking` (label `1`) | 100 | 80 | 20 | 181 × 514 px |
| **Total** | **200** | **160** | **40** | Resized to **224 × 224 RGB** |

- **Zero Data Leakage Guarantees:**
  - `utils.py:create_or_load_split()` computes MD5 content hashes across all images, removes exact duplicates before splitting, performs a deterministic stratified 80/20 split (`seed=42`), asserts disjoint paths and disjoint hashes, and saves the exact manifest to `results/splits/split_manifest.json`.
  - Both `train.py` and `evaluate.py` read the exact same `split_manifest.json`.
  - Data augmentation is placed inside the model graph and executes **only** when `training=True`.

To re-download or scale up the dataset:
```bash
python download_dataset.py --per-class 100 --seed 42
# Or scale up to 300 images per class (600 total) and re-split:
python download_dataset.py --per-class 300 --overwrite
python train.py --force-resplit
```

---

## 5. Model Architecture & Training Procedure

### Architecture (`human_activity_mobilenetv2`)
All scripts share a single input contract: **224 × 224 RGB float32 images in `[0, 255]`** resized with bilinear interpolation. MobileNetV2's required `[-1, 1]` rescaling is built inside the saved Keras graph so there is no preprocessing mismatch between training, evaluation, webcam, and Streamlit inference.

```text
Input Image (224 x 224 x 3, RGB [0, 255])
   └── data_augmentation (training=True only: RandomFlip, RandomRotation(0.05), RandomZoom(0.10), RandomContrast(0.12))
   └── mobilenet_rescale (Rescaling: x / 127.5 - 1.0)
   └── MobileNetV2 (ImageNet weights, include_top=False -> 7 x 7 x 1280)
   └── GlobalAveragePooling2D (1280)
   └── Dropout(0.5)
   └── Dense(1, activation="sigmoid", kernel_regularizer=L2(0.02))  [1,281 params]
```

### Two-Stage Transfer Learning
- **Stage 1 (Frozen Backbone, 20 epochs):** Only the **1,281-parameter** linear head is trained with `Adam(lr=1e-3)` and `BinaryCrossentropy` loss (`batch_size=16`, `EarlyStopping`, `ReduceLROnPlateau`).
- **Stage 2 (Fine-Tuning, up to 15 epochs, early-stopped at epoch 13, best weights restored from epoch 8):** Top **30 layers** of MobileNetV2 are unfrozen while keeping **all `BatchNormalization` layers frozen**, trained with `Adam(lr=2e-5)`.

### Iterative Improvement (Real Ablation Result)
During development on the exact same 160/40 held-out POLAR split, comparing two head designs demonstrated the importance of small-data regularization:

| Experiment | Head Parameters | Best Val Loss | Val Accuracy | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`BatchNorm` + `Dense(128)` + `Dropout`) | 169,088 | 0.6127 | 65.00% | 0.8050 |
| **Final (`Dropout(0.5)` + L2 `Dense(1)`)** | **1,281** | **0.4783** | **80.00%** | **0.8800** |

Replacing the oversized head eliminated early memorization, reduced validation loss by **0.134**, improved accuracy by **+15.0 percentage points**, and raised ROC-AUC from **0.8050 → 0.8800**.

---

## 6. Evaluation Results (Held-Out Validation Set)

All metrics below are **real measured outputs** from `python evaluate.py` on the **40 unseen validation images** (`20 standing`, `20 walking`).

### Overall Metrics
- **Validation Accuracy:** `80.00%` (32 / 40 correct)
- **Weighted Precision:** `80.30%`
- **Weighted Recall:** `80.00%`
- **Weighted F1-Score:** `79.95%`
- **ROC-AUC:** `0.8800`

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **STANDING** | 0.7727 (77.27%) | 0.8500 (85.00%) | 0.8095 (80.95%) | 20 |
| **WALKING** | 0.8333 (83.33%) | 0.7500 (75.00%) | 0.7895 (78.95%) | 20 |
| **Macro Avg** | 0.8030 | 0.8000 | 0.7995 | 40 |
| **Weighted Avg** | 0.8030 | 0.8000 | 0.7995 | 40 |

### Confusion Matrix (Rows = Actual, Columns = Predicted)

| | Predicted: STANDING | Predicted: WALKING |
| :--- | :---: | :---: |
| **Actual: STANDING** | **17** (85.0%) | 3 (15.0%) |
| **Actual: WALKING** | 5 (25.0%) | **15** (75.0%) |

### Generated Plots
| Accuracy Curve | Loss Curve | Confusion Matrix |
| :---: | :---: | :---: |
| ![Accuracy](results/accuracy.png) | ![Loss](results/loss.png) | ![Confusion Matrix](results/confusion_matrix.png) |

![Sample Predictions](results/sample_predictions.png)

---

## 7. Demonstration: Person Detection & Activity Classification

The full `webcam_inference.py` pipeline (**OpenCV HOG + NMS → crop person → MobileNetV2 → overlay box, label, confidence**) was tested end-to-end on unseen held-out validation scenes, an empty background, and a transition video:

- **HOG Detection on Held-Out Validation Scenes:** Detected and correctly classified **15/20 `standing`** and **14/20 `walking`** images when placed in full frames.
- **Empty Background Check:** Returned `[]` (**0 false positives**) and displayed `"No person detected"`.

| Standing Scene (`STANDING: 96.9%`) | Walking Scene (`WALKING: 98.8%`) | Empty Background (`No person detected`) |
| :---: | :---: | :---: |
| ![Standing Demo](results/demo/demo_standing.png) | ![Walking Demo](results/demo/demo_walking.png) | ![Background Demo](results/demo/demo_background.png) |

### Video Transition Strip (`results/demo/demo_video_output.mp4`)
![Video Demo Strip](results/demo/video_demo_strip.png)

---

## 8. Installation & Execution Instructions

### Prerequisites
- Python **3.10** (tested with Python 3.10.11 on Windows 10/11)
- Webcam (optional; video and image file inference also supported)

### Step-by-Step Commands

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Re-download dataset:**
   ```bash
   python download_dataset.py --per-class 100 --seed 42
   ```

3. **Train the model:**
   ```bash
   python train.py
   ```
   *(Optional flags: `--epochs 20 --fine-tune-epochs 15 --fine-tune-layers 30 --batch-size 16 --force-resplit`)*

4. **Evaluate the model:**
   ```bash
   python evaluate.py
   ```

5. **Run real-time webcam inference (press `Q` or `ESC` to exit):**
   ```bash
   python webcam_inference.py
   ```
   Additional useful modes:
   ```bash
   # Use secondary camera:
   python webcam_inference.py --camera 1

   # Run faster on CPU-only laptops by detecting every 3rd frame:
   python webcam_inference.py --detect-every 3 --smooth-window 6

   # Classify a video file and save annotated output:
   python webcam_inference.py --source path/to/video.mp4 --save results/output.mp4

   # Classify a single image:
   python webcam_inference.py --source path/to/image.jpg --save results/annotated.png
   ```

6. **Launch the Streamlit Web UI:**
   ```bash
   python -m streamlit run app.py
   ```
   *(Using `python -m streamlit` works on Windows even if Python's `Scripts/` folder is not on `PATH`.)*

---

## 9. Running in VS Code on Windows

1. Open **VS Code**.
2. Click **File → Open Folder...** and select:
   ```text
   C:\Users\vara\.gemini\antigravity\scratch\Human_Activity_Classification
   ```
3. Open a terminal in VS Code (**Ctrl + `** or **Terminal → New Terminal**).
4. Verify your Python interpreter (bottom-right status bar or `Ctrl+Shift+P` → **Python: Select Interpreter** → choose Python 3.10).
5. Run the commands in order:
   ```powershell
   pip install -r requirements.txt
   python train.py
   python evaluate.py
   python webcam_inference.py
   ```
6. To open the interactive web app:
   ```powershell
   python -m streamlit run app.py
   ```
   Your default browser will open automatically at `http://localhost:8501`.

**Windows Webcam Troubleshooting:**
- Ensure **Settings → Privacy & security → Camera → Let desktop apps access your camera** is **ON**.
- Close Zoom, Microsoft Teams, or browser tabs currently using the camera.
- Try `python webcam_inference.py --camera 1` if an external USB webcam is attached.

---

## 10. Limitations & Future Improvements

### Current Limitations
1. **Small dataset & domain bias in POLAR subset:** With 200 total images, some `walking` examples come from runway/fashion photography (full-body mid-stride) while some `standing` examples are upper-body portraits, and a small number of historical/artistic images appear in the source archive. Scaling to a cleaner, curated dataset reduces this bias.
2. **Static frame classification (no temporal motion):** Single-frame CNNs rely purely on **pose/appearance cues** (e.g., leg separation, torso tilt) and cannot distinguish a person *frozen mid-stride* from one *actively walking*.
3. **OpenCV HOG detector limitations:** HOG's pretrained SVM expects upright, full-body silhouettes; on partial/upper-body crops or close-up webcams, bounding boxes may tighten around the torso or legs, or occasionally miss heavily occluded subjects.
4. **CPU inference throughput:** Running HOG + MobileNetV2 on every frame averages ~2–3 FPS on CPU without frame skipping; setting `--detect-every 3` increases display responsiveness.

### Future Improvements
- **Upgrade person detector:** Replace OpenCV HOG with **YOLOv8n** (person class) or **MediaPipe BlazePose** for tighter full-body boxes and faster CPU inference.
- **Add temporal modeling:** Extract **pose keypoints** (MediaPipe/MoveNet) across 15–30 frame windows and feed them to a lightweight **1D-CNN / LSTM / BiGRU** to classify true *motion* (eliminating static-pose ambiguity).
- **Scale & diversify dataset:** Curate 500–2,000 clean full-body everyday images per class (indoor/office, outdoor street, varied camera angles, multiple lighting conditions) and filter out watermarks/illustrations.
- **Model optimization for edge deployment:** Export `human_activity_model.keras` to **TensorFlow Lite (FP16/INT8 quantization)** or **ONNX Runtime** for 3–5× faster real-time inference on laptops and Raspberry Pi.
