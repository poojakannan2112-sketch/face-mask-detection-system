import base64
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from model.predict import model_exists, predict_mask

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def decode_base64_image(data_url: str) -> bytes:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return base64.b64decode(data_url)


@app.route("/")
def index():
    return render_template("index.html", model_ready=model_exists())


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_ready": model_exists()})


@app.route("/api/predict", methods=["POST"])
def predict():
    if not model_exists():
        return jsonify({
            "error": "Model not loaded. Run: python scripts/bootstrap_model.py or python train_model.py"
        }), 503

    image_bytes = None

    if "image" in request.files:
        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Use PNG, JPG, JPEG, or WEBP."}), 400
        image_bytes = file.read()

    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        data_url = payload.get("image")
        if not data_url:
            return jsonify({"error": "No image data provided"}), 400
        try:
            image_bytes = decode_base64_image(data_url)
        except Exception:
            return jsonify({"error": "Invalid base64 image data"}), 400
    else:
        return jsonify({"error": "Send multipart file or JSON with base64 image"}), 400

    try:
        result = predict_mask(image_bytes)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    if not model_exists():
        print("\n⚠  No pre-trained model found. Run:")
        print("   py -3.12 scripts/download_pretrained.py")
        print("   — or train your own: py -3.12 train_model.py\n")

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
