"""
Train the face mask detector.

Dataset layout:
  data/
    with_mask/     <- images of faces wearing masks
    without_mask/  <- images of faces without masks

Usage:
  python train_model.py
  python train_model.py --epochs 15 --data-dir data
"""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from model.architecture import build_mask_detector

IMG_SIZE = (224, 224)
MODEL_PATH = Path(__file__).parent / "model" / "mask_detector.h5"


def load_dataset(data_dir: Path):
    """Load labeled images from with_mask / without_mask folders."""
    samples = []
    labels = []

    for label, folder in enumerate(["without_mask", "with_mask"]):
        folder_path = data_dir / folder
        if not folder_path.exists():
            continue
        for path in folder_path.glob("*"):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            try:
                img = Image.open(path).convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)
                samples.append(np.array(img, dtype=np.float32) / 255.0)
                labels.append(label)
            except Exception as exc:
                print(f"Skipping {path}: {exc}")

    if not samples:
        raise ValueError(
            f"No images found in {data_dir}/with_mask or {data_dir}/without_mask"
        )

    x = np.array(samples)
    y = np.array(labels, dtype=np.float32)
    return x, y


def train(data_dir: Path, epochs: int, batch_size: int, validation_split: float):
    print(f"Loading dataset from {data_dir}...")
    x, y = load_dataset(data_dir)
    print(f"Loaded {len(x)} images ({int(y.sum())} with mask, {len(y) - int(y.sum())} without)")

    indices = np.arange(len(x))
    np.random.shuffle(indices)
    x, y = x[indices], y[indices]

    split = int(len(x) * (1 - validation_split))
    x_train, x_val = x[:split], x[split:]
    y_train, y_val = y[:split], y[split:]

    model = build_mask_detector()
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        ModelCheckpoint(str(MODEL_PATH), monitor="val_accuracy", save_best_only=True),
    ]

    print("Training...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
    )

    model.save(str(MODEL_PATH))
    final_acc = history.history["val_accuracy"][-1]
    print(f"Training complete. Val accuracy: {final_acc:.2%}")
    print(f"Model saved to {MODEL_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Train face mask detection model")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-split", type=float, default=0.2)
    args = parser.parse_args()

    tf.random.set_seed(42)
    np.random.seed(42)
    train(args.data_dir, args.epochs, args.batch_size, args.validation_split)


if __name__ == "__main__":
    main()
