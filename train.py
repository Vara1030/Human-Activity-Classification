"""
Train a MobileNetV2 transfer-learning classifier for Human Activity Classification
(Standing vs Walking).

Key design choices:
- Deterministic, MD5-deduplicated 80/20 stratified train/val split (no data leakage)
- 224x224 RGB images preprocessed identically to MobileNetV2 ([-1, 1])
- Training-only data augmentation (horizontal flip, small rotation, zoom, brightness/contrast)
- Two-stage transfer learning:
    Stage 1: Train custom classification head with frozen MobileNetV2 backbone
    Stage 2: Optional fine-tuning of top backbone layers with low learning rate
- Saves best model as models/human_activity_model.keras
- Generates results/accuracy.png, results/loss.png, and results/training_history.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

# Suppress verbose TensorFlow info/warning logs for cleaner CLI output
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from utils import (
    ACCURACY_PLOT_PATH,
    CLASS_NAMES,
    DATASET_DIR,
    HISTORY_PATH,
    IMAGE_SIZE,
    LOSS_PLOT_PATH,
    MODEL_PATH,
    SPLIT_MANIFEST_PATH,
    create_or_load_split,
    ensure_project_dirs,
    resolve_manifest_path,
)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _decode_and_resize(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)
    return img, tf.cast(label, tf.float32)


def build_tf_dataset(
    entries: List[Dict],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tf.data.Dataset:
    paths = [str(resolve_manifest_path(e["path"])) for e in entries]
    labels = [int(e["label"]) for e in entries]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(dropout_rate: float = 0.5, l2_reg: float = 0.02) -> Tuple[keras.Model, keras.Model]:
    """
    Build a MobileNetV2 transfer learning model tailored for small datasets (~200 images):
    - Built-in augmentation active strictly during training=True
    - Compact, strongly regularized linear head (1,281 params) to prevent overfitting
    - Internal MobileNetV2 [-1, 1] rescaling so train/eval/inference share one [0, 255] contract
    """
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.12),
        ],
        name="data_augmentation",
    )

    inputs = keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="input_image")
    x = data_augmentation(inputs)
    # Match MobileNetV2 expected input range [-1, 1]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(x)

    base_model = keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(
        1,
        activation="sigmoid",
        kernel_regularizer=keras.regularizers.l2(l2_reg),
        name="activity_probability",
    )(x)

    model = keras.Model(inputs, outputs, name="human_activity_mobilenetv2")
    return model, base_model


def plot_training_curves(history_dict: Dict[str, List[float]], stage1_epochs: int) -> None:
    epochs = list(range(1, len(history_dict["accuracy"]) + 1))

    # Accuracy Plot
    plt.figure(figsize=(8.5, 5.2), dpi=140)
    plt.plot(epochs, history_dict["accuracy"], label="Train Accuracy", linewidth=2.2, color="#1f77b4", marker="o", markersize=4)
    plt.plot(epochs, history_dict["val_accuracy"], label="Validation Accuracy", linewidth=2.2, color="#ff7f0e", marker="s", markersize=4)
    if 0 < stage1_epochs < len(epochs):
        plt.axvline(stage1_epochs + 0.5, color="#666666", linestyle="--", linewidth=1.4, label="Fine-Tuning Start")
    plt.title("Training vs Validation Accuracy (MobileNetV2)", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Accuracy", fontsize=11)
    plt.ylim(0.0, 1.05)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(ACCURACY_PLOT_PATH, dpi=140)
    plt.close()

    # Loss Plot
    plt.figure(figsize=(8.5, 5.2), dpi=140)
    plt.plot(epochs, history_dict["loss"], label="Train Loss", linewidth=2.2, color="#2ca02c", marker="o", markersize=4)
    plt.plot(epochs, history_dict["val_loss"], label="Validation Loss", linewidth=2.2, color="#d62728", marker="s", markersize=4)
    if 0 < stage1_epochs < len(epochs):
        plt.axvline(stage1_epochs + 0.5, color="#666666", linestyle="--", linewidth=1.4, label="Fine-Tuning Start")
    plt.title("Training vs Validation Loss (MobileNetV2)", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Binary Cross-Entropy Loss", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=140)
    plt.close()


def merge_histories(h1: Dict[str, List[float]], h2: Dict[str, List[float]] | None) -> Dict[str, List[float]]:
    merged: Dict[str, List[float]] = {}
    keys = ("loss", "accuracy", "val_loss", "val_accuracy")
    for k in keys:
        vals = list(h1.get(k, []))
        if h2:
            vals.extend(h2.get(k, []))
        merged[k] = [float(v) for v in vals]
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 model for Standing vs Walking classification."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR, help="Path to dataset directory.")
    parser.add_argument("--epochs", type=int, default=20, help="Stage 1 epochs (frozen backbone).")
    parser.add_argument("--fine-tune-epochs", type=int, default=15, help="Stage 2 epochs (fine-tuning top layers).")
    parser.add_argument("--fine-tune-layers", type=int, default=30, help="Number of top MobileNetV2 layers to unfreeze.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate for Stage 1.")
    parser.add_argument("--fine-tune-lr", type=float, default=2e-5, help="Learning rate for Stage 2 fine-tuning.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio (default 0.2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--force-resplit", action="store_true", help="Regenerate train/val split manifest.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    set_seeds(args.seed)

    print("=" * 68)
    print("  Human Activity Classification - Training (Standing vs Walking)")
    print("=" * 68)

    try:
        manifest = create_or_load_split(
            dataset_dir=args.dataset_dir,
            manifest_path=SPLIT_MANIFEST_PATH,
            val_ratio=args.val_ratio,
            seed=args.seed,
            force_resplit=args.force_resplit,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}")
        raise SystemExit(1)

    train_entries = manifest["train"]
    val_entries = manifest["val"]

    train_labels = np.array([e["label"] for e in train_entries])
    val_labels = np.array([e["label"] for e in val_entries])

    print(f"[INFO] Split manifest: {SPLIT_MANIFEST_PATH}")
    print(
        f"[INFO] Training images:   {len(train_entries)} "
        f"(standing={int((train_labels == 0).sum())}, walking={int((train_labels == 1).sum())})"
    )
    print(
        f"[INFO] Validation images: {len(val_entries)} "
        f"(standing={int((val_labels == 0).sum())}, walking={int((val_labels == 1).sum())})"
    )
    print(f"[INFO] Image size:        {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} RGB")
    print(f"[INFO] Class mapping:     0={CLASS_NAMES[0]}, 1={CLASS_NAMES[1]}")

    # Compute balanced class weights to handle any slight class imbalance
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_labels)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    print(f"[INFO] Class weights:     {class_weight}")

    train_ds = build_tf_dataset(train_entries, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_ds = build_tf_dataset(val_entries, batch_size=args.batch_size, shuffle=False, seed=args.seed)

    model, base_model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )

    print("\n[INFO] Model Summary:")
    model.summary()

    # Track best checkpoint across both stages using val_accuracy with val_loss tie-break via separate checkpoint
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    )
    early_stop_s1 = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1,
    )
    reduce_lr_s1 = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )

    print(f"\n[STAGE 1/2] Training classification head (frozen MobileNetV2) for up to {args.epochs} epochs...")
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=[checkpoint_cb, early_stop_s1, reduce_lr_s1],
        verbose=1,
    )

    stage1_epochs_ran = len(hist1.history.get("loss", []))
    hist2_dict = None

    if args.fine_tune_epochs > 0 and args.fine_tune_layers > 0:
        print(
            f"\n[STAGE 2/2] Fine-tuning top {args.fine_tune_layers} MobileNetV2 layers "
            f"(keeping BatchNorm frozen) for up to {args.fine_tune_epochs} epochs..."
        )
        base_model.trainable = True
        cutoff = max(0, len(base_model.layers) - args.fine_tune_layers)
        for i, layer in enumerate(base_model.layers):
            if i < cutoff or isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

        trainable_count = sum(int(np.prod(v.shape)) for v in model.trainable_weights)
        print(f"[INFO] Trainable parameters in Stage 2: {trainable_count:,}")

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss=keras.losses.BinaryCrossentropy(),
            metrics=["accuracy"],
        )

        # Evaluate baseline val_loss from Stage 1 so checkpoint only overwrites if improved
        stage1_val_loss, stage1_val_acc = model.evaluate(val_ds, verbose=0)
        print(f"[INFO] Starting Stage 2 from val_loss={stage1_val_loss:.4f}, val_accuracy={stage1_val_acc:.4f}")

        checkpoint_s2 = keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            initial_value_threshold=float(stage1_val_loss),
            verbose=1,
        )
        early_stop_s2 = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        )
        reduce_lr_s2 = keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        )

        hist2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            class_weight=class_weight,
            callbacks=[checkpoint_s2, early_stop_s2, reduce_lr_s2],
            verbose=1,
        )
        hist2_dict = hist2.history

    merged_history = merge_histories(hist1.history, hist2_dict)
    merged_history["stage1_epochs"] = stage1_epochs_ran

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(merged_history, f, indent=2)

    plot_training_curves(merged_history, stage1_epochs=stage1_epochs_ran)

    # Reload best saved model and report true final validation performance
    best_model = keras.models.load_model(MODEL_PATH)
    final_val_loss, final_val_acc = best_model.evaluate(val_ds, verbose=0)

    print("\n" + "=" * 68)
    print("  Training Complete")
    print("=" * 68)
    print(f"  Best saved model:        {MODEL_PATH}")
    print(f"  Final validation loss:   {final_val_loss:.4f}")
    print(f"  Final validation acc:    {final_val_acc * 100:.2f}%")
    print(f"  Accuracy plot saved to:  {ACCURACY_PLOT_PATH}")
    print(f"  Loss plot saved to:      {LOSS_PLOT_PATH}")
    print("\nNext step: Run 'python evaluate.py' to generate confusion matrix and classification report.")


if __name__ == "__main__":
    main()
