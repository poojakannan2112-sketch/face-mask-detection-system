"""
Download the pre-trained MobileNetV2 face mask detector.

This script:
  1. Downloads a public Kaggle face-mask dataset (if missing)
  2. Trains MobileNetV2 on that dataset (unless weights already exist)
  3. Saves model/mask_detector.h5 and model/model_info.json

Requires Python 3.10–3.12 and TensorFlow.

Usage:
  py -3.12 scripts/download_pretrained.py
  py -3.12 scripts/download_pretrained.py --force   # retrain even if weights exist
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_ZIP_URL = "https://www.kaggle.com/api/v1/datasets/download/omkargurav/face-mask-dataset"
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "model" / "mask_detector.h5"
INFO_PATH = ROOT / "model" / "model_info.json"
IMG_SIZE = (224, 224)


def download_dataset() -> bool:
    """Download and extract the Kaggle face-mask dataset."""
    with_mask = DATA_DIR / "with_mask"
    without_mask = DATA_DIR / "without_mask"

    if with_mask.exists() and without_mask.exists():
        count = len(list(with_mask.glob("*"))) + len(list(without_mask.glob("*")))
        if count > 100:
            print(f"Dataset already present ({count} images)")
            return True

    zip_path = ROOT / "face_mask_dataset.zip"
    extract_dir = ROOT / "_dataset_extract"

    try:
        print("Downloading face mask dataset (~163 MB)...")
        urllib.request.urlretrieve(DATA_ZIP_URL, zip_path)

        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir()

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        # Kaggle archive: with_mask/ and without_mask/ at root or nested
        for name in ("with_mask", "without_mask"):
            src = extract_dir / name
            if not src.exists():
                matches = list(extract_dir.rglob(name))
                src = matches[0] if matches else None
            if src and src.is_dir():
                dest = DATA_DIR / name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src, dest)

        zip_path.unlink(missing_ok=True)
        shutil.rmtree(extract_dir, ignore_errors=True)

        total = len(list(with_mask.glob("*"))) + len(list(without_mask.glob("*")))
        print(f"Dataset ready: {total} images")
        return total > 0
    except Exception as exc:
        print(f"Dataset download failed: {exc}")
        return False


def train_and_save(epochs: int = 12, batch_size: int = 32) -> bool:
    """Train MobileNetV2 and save pre-trained weights."""
    import numpy as np
    import tensorflow as tf
    from PIL import Image
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam

    from model.architecture import build_mask_detector

    samples, labels = [], []
    for label, folder in enumerate(["without_mask", "with_mask"]):
        folder_path = DATA_DIR / folder
        if not folder_path.exists():
            print(f"Missing folder: {folder_path}")
            return False
        for path in folder_path.iterdir():
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            try:
                img = Image.open(path).convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)
                samples.append(np.array(img, dtype=np.float32) / 255.0)
                labels.append(label)
            except Exception:
                pass

    if len(samples) < 50:
        print("Not enough images to train.")
        return False

    x = np.array(samples)
    y = np.array(labels, dtype=np.float32)
    indices = np.arange(len(x))
    np.random.shuffle(indices)
    x, y = x[indices], y[indices]

    split = int(len(x) * 0.85)
    x_train, x_val = x[:split], x[split:]
    y_train, y_val = y[:split], y[split:]

    print(f"Training on {len(x_train)} images, validating on {len(x_val)}...")

    tf.random.set_seed(42)
    np.random.seed(42)

    model = build_mask_detector()
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ModelCheckpoint(str(MODEL_PATH), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(str(MODEL_PATH))

    val_acc = max(history.history["val_accuracy"])
    info = {
        "name": "MaskGuard MobileNetV2",
        "architecture": "MobileNetV2 + GlobalAveragePooling + Dense(128) + Sigmoid",
        "input_size": list(IMG_SIZE) + [3],
        "classes": ["No Mask", "Mask"],
        "trained_on": "Kaggle face-mask-dataset (omkargurav)",
        "training_samples": len(x_train),
        "validation_samples": len(x_val),
        "validation_accuracy": round(float(val_acc), 4),
        "epochs": epochs,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_file": "mask_detector.h5",
    }
    INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"\nPre-trained model saved: {MODEL_PATH}")
    print(f"Validation accuracy: {val_acc:.2%}")
    print(f"Model info: {INFO_PATH}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download dataset and build pre-trained model")
    parser.add_argument("--force", action="store_true", help="Retrain even if model exists")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if MODEL_PATH.exists() and not args.force:
        print(f"Pre-trained model already exists: {MODEL_PATH}")
        print("Use --force to retrain.")
        return

    if sys.version_info >= (3, 13):
        print("TensorFlow requires Python 3.10–3.12. Run with: py -3.12 scripts/download_pretrained.py")
        sys.exit(1)

    try:
        import tensorflow  # noqa: F401
    except ImportError:
        print("TensorFlow not installed. Run: py -3.12 -m pip install -r requirements.txt")
        sys.exit(1)

    if not download_dataset():
        sys.exit(1)

    if not train_and_save(epochs=args.epochs, batch_size=args.batch_size):
        sys.exit(1)


if __name__ == "__main__":
    main()
