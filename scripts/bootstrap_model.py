"""
Create a starter model when no trained weights exist.

Downloads a small public sample dataset and runs a short training pass
so the app works out of the box. For production accuracy, train on your
own data with: python train_model.py
"""

import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.optimizers import Adam

from model.architecture import build_mask_detector

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "model" / "mask_detector.h5"
SAMPLE_ZIP_URL = (
    "https://github.com/pratikkayal/FD-Master/raw/master/archive.zip"
)
IMG_SIZE = (224, 224)


def download_sample_data() -> bool:
    """Try to download and extract sample mask dataset."""
    if (DATA_DIR / "with_mask").exists() and (DATA_DIR / "without_mask").exists():
        with_count = len(list((DATA_DIR / "with_mask").glob("*")))
        without_count = len(list((DATA_DIR / "without_mask").glob("*")))
        if with_count > 0 and without_count > 0:
            print(f"Dataset already present ({with_count + without_count} images)")
            return True

    zip_path = ROOT / "sample_data.zip"
    try:
        print("Downloading sample dataset...")
        urllib.request.urlretrieve(SAMPLE_ZIP_URL, zip_path)
        extract_dir = ROOT / "_extract"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir()

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        for name in ("with_mask", "without_mask"):
            src = extract_dir / "archive" / name
            if not src.exists():
                src = next(extract_dir.rglob(name), None)
            if src and src.is_dir():
                dest = DATA_DIR / name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src, dest)

        shutil.rmtree(extract_dir, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        return True
    except Exception as exc:
        print(f"Download failed: {exc}")
        return False


def load_images(data_dir: Path, max_per_class: int = 200):
    x, y = [], []
    for label, folder in enumerate(["without_mask", "with_mask"]):
        paths = list((data_dir / folder).glob("*"))[:max_per_class]
        for path in paths:
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            try:
                img = Image.open(path).convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)
                x.append(np.array(img, dtype=np.float32) / 255.0)
                y.append(label)
            except Exception:
                pass
    return np.array(x), np.array(y, dtype=np.float32)


def quick_train(x, y, epochs=5):
    model = build_mask_detector()
    model.compile(optimizer=Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.fit(x, y, epochs=epochs, batch_size=16, validation_split=0.15, verbose=1)
    model.save(str(MODEL_PATH))
    print(f"Bootstrap model saved to {MODEL_PATH}")


def main():
    if MODEL_PATH.exists():
        print("Model already exists. Delete mask_detector.h5 to re-bootstrap.")
        return

    tf.random.set_seed(42)
    np.random.seed(42)

    if not download_sample_data():
        print(
            "Could not download sample data.\n"
            "Place images in data/with_mask and data/without_mask, then run:\n"
            "  python train_model.py"
        )
        return

    x, y = load_images(DATA_DIR)
    if len(x) < 20:
        print("Not enough sample images for bootstrap training.")
        return

    print(f"Quick-training on {len(x)} images...")
    quick_train(x, y)


if __name__ == "__main__":
    main()
