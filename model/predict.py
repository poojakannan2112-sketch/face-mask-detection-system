import os
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from utils.image_utils import preprocess_image

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "mask_detector.h5"

LABELS = {0: "No Mask", 1: "Mask"}
_model = None


def _load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run: py -3.12 scripts/download_pretrained.py"
            )
        _model = load_model(str(MODEL_PATH), compile=False)
    return _model


def predict_mask(image_bytes: bytes) -> dict:
    """Run inference and return label, confidence, and raw probability."""
    model = _load_model()
    tensor = preprocess_image(image_bytes)
    probability = float(model.predict(tensor, verbose=0)[0][0])

    if probability >= 0.5:
        label = LABELS[1]
        confidence = probability
    else:
        label = LABELS[0]
        confidence = 1.0 - probability

    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "probability": round(probability, 4),
        "model_loaded": True,
    }


def model_exists() -> bool:
    return MODEL_PATH.exists()
