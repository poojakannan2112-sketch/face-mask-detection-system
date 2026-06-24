"""Quick sanity check for the pre-trained mask detector."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.predict import model_exists, predict_mask


def main():
    if not model_exists():
        print("Model not found. Run: py -3.12 scripts/download_pretrained.py")
        sys.exit(1)

    # 1x1 white pixel smoke test — should return a valid prediction dict
    from PIL import Image
    import io

    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    result = predict_mask(buf.getvalue())

    print("Model loaded successfully.")
    print(f"  Label:      {result['label']}")
    print(f"  Confidence: {result['confidence']}%")
    print(f"  Probability:{result['probability']}")


if __name__ == "__main__":
    main()
