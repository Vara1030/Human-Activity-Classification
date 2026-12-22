"""
Evaluate the trained MobileNetV2 model on the held-out validation split.

Generates:
- results/confusion_matrix.png
- results/classification_report.txt
- results/metrics.json
- results/sample_predictions.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow import keras

from utils import (
    CLASS_LABELS_DISPLAY,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    IMAGE_SIZE,
    METRICS_PATH,
    MODEL_PATH,
    REPORT_PATH,
    SAMPLE_PREDICTIONS_PATH,
    SPLIT_MANIFEST_PATH,
    ensure_project_dirs,
    load_image_rgb,
    resolve_manifest_path,
)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(CLASS_LABELS_DISPLAY))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(CLASS_LABELS_DISPLAY, fontsize=11, fontweight="bold")
    ax.set_yticklabels(CLASS_LABELS_DISPLAY, fontsize=11, fontweight="bold")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            color = "white" if count > thresh else "#111111"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    ax.set_ylabel("Actual Label", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_title("Confusion Matrix (Validation Set)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_sample_predictions(
    images: List[np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    out_path: Path,
    max_items: int = 12,
) -> None:
    if not images:
        return

    # Interleave standing and walking examples for a balanced showcase
    idx_0 = [i for i, y in enumerate(y_true) if y == 0]
    idx_1 = [i for i, y in enumerate(y_true) if y == 1]
    selected: List[int] = []
    for a, b in zip(idx_0, idx_1):
        selected.extend([a, b])
        if len(selected) >= max_items:
            break
    if len(selected) < max_items:
        remaining = [i for i in range(len(images)) if i not in selected]
        selected.extend(remaining[: max_items - len(selected)])
    selected = selected[:max_items]

    cols = 4
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.15, rows * 3.65), dpi=130)
    axes_flat = np.array(axes).reshape(-1)

    for ax_idx, sample_idx in enumerate(selected):
        ax = axes_flat[ax_idx]
        ax.imshow(images[sample_idx].astype(np.uint8))
        true_lbl = CLASS_LABELS_DISPLAY[int(y_true[sample_idx])]
        pred_lbl = CLASS_LABELS_DISPLAY[int(y_pred[sample_idx])]
        p_walk = float(probs[sample_idx])
        conf = (p_walk if y_pred[sample_idx] == 1 else 1.0 - p_walk) * 100.0
        correct = int(y_true[sample_idx]) == int(y_pred[sample_idx])
        color = "#1f8a4c" if correct else "#c0392b"
        ax.set_title(
            f"Pred: {pred_lbl} ({conf:.1f}%)\nActual: {true_lbl}",
            fontsize=9.5,
            fontweight="bold",
            color=color,
            pad=6,
        )
        ax.axis("off")

    for ax_idx in range(len(selected), len(axes_flat)):
        axes_flat[ax_idx].axis("off")

    fig.suptitle("Validation Sample Predictions", fontsize=14, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.89, bottom=0.03, hspace=0.32, wspace=0.12)
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    ensure_project_dirs()

    print("=" * 68)
    print("  Human Activity Classification - Evaluation (Standing vs Walking)")
    print("=" * 68)

    if not MODEL_PATH.exists():
        print(f"\n[ERROR] Trained model not found at '{MODEL_PATH}'.")
        print("Please run 'python train.py' first.")
        raise SystemExit(1)

    if not SPLIT_MANIFEST_PATH.exists():
        print(f"\n[ERROR] Split manifest not found at '{SPLIT_MANIFEST_PATH}'.")
        print("Please run 'python train.py' first so evaluation uses the exact held-out validation set.")
        raise SystemExit(1)

    with open(SPLIT_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    val_entries = manifest["val"]
    train_entries = manifest["train"]

    print(f"[INFO] Loading model: {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)

    images_list: List[np.ndarray] = []
    y_true_list: List[int] = []

    for entry in val_entries:
        img_path = resolve_manifest_path(entry["path"])
        if not img_path.exists():
            raise FileNotFoundError(f"Validation image missing: {img_path}")
        raw = tf.io.read_file(str(img_path))
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
        images_list.append(tf.cast(img, tf.float32).numpy())
        y_true_list.append(int(entry["label"]))

    X_val = np.stack(images_list, axis=0)
    y_true = np.array(y_true_list, dtype=np.int32)

    print(f"[INFO] Running inference on {len(X_val)} held-out validation images...")
    raw_probs = model.predict(X_val, batch_size=16, verbose=0).reshape(-1)
    y_pred = (raw_probs >= 0.5).astype(np.int32)

    acc = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    auc = float(roc_auc_score(y_true, raw_probs)) if len(np.unique(y_true)) == 2 else None
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=list(CLASS_LABELS_DISPLAY),
        digits=4,
        zero_division=0,
    )

    print("\nClassification Report:")
    print("-" * 68)
    print(report_text)
    print(f"Overall Accuracy : {acc * 100:.2f}%")
    print(f"Weighted F1-Score: {f1 * 100:.2f}%")
    if auc is not None:
        print(f"ROC-AUC          : {auc:.4f}")
    print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
    print(cm)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("Human Activity Classification - Validation Evaluation Report\n")
        f.write("=" * 64 + "\n\n")
        f.write(f"Model Path: {MODEL_PATH}\n")
        f.write(f"Train Samples: {len(train_entries)}\n")
        f.write(f"Validation Samples: {len(val_entries)}\n")
        f.write(f"Accuracy: {acc * 100:.2f}%\n")
        if auc is not None:
            f.write(f"ROC-AUC: {auc:.4f}\n")
        f.write("\n" + report_text + "\n")
        f.write("Confusion Matrix (rows=Actual [STANDING, WALKING], cols=Predicted):\n")
        f.write(np.array2string(cm) + "\n")

    plot_confusion_matrix(cm, CONFUSION_MATRIX_PATH)
    plot_sample_predictions(images_list, y_true, y_pred, raw_probs, SAMPLE_PREDICTIONS_PATH)

    # Save structured metrics JSON for README/UI (no hardcoded or fabricated values)
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    metrics_payload: Dict = {
        "train_count": len(train_entries),
        "val_count": len(val_entries),
        "val_standing_count": int((y_true == 0).sum()),
        "val_walking_count": int((y_true == 1).sum()),
        "total_count": len(train_entries) + len(val_entries),
        "accuracy": round(acc, 6),
        "precision_weighted": round(precision, 6),
        "recall_weighted": round(recall, 6),
        "f1_weighted": round(f1, 6),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cls: {
                "precision": round(float(report_dict[cls]["precision"]), 6),
                "recall": round(float(report_dict[cls]["recall"]), 6),
                "f1_score": round(float(report_dict[cls]["f1-score"]), 6),
                "support": int(report_dict[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
        "model_path": str(MODEL_PATH.name),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\nSaved evaluation artifacts:")
    print(f"  - {CONFUSION_MATRIX_PATH}")
    print(f"  - {REPORT_PATH}")
    print(f"  - {METRICS_PATH}")
    print(f"  - {SAMPLE_PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
