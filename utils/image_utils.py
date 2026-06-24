import io

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Convert raw image bytes to a model-ready batch tensor."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)
