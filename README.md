# Face Mask Detection

AI-powered face mask detection web app using **Flask**, **TensorFlow/Keras**, and a modern dark-themed frontend.

## Features

- Upload image for mask detection
- Webcam capture and real-time analysis
- Confidence score and prediction result
- Mobile-responsive professional UI
- MobileNetV2 transfer learning model

## Project Structure

```
vac/
├── app.py                  # Flask server
├── train_model.py          # Full training script
├── requirements.txt
├── model/
│   ├── architecture.py     # MobileNetV2 classifier
│   ├── predict.py            # Inference logic
│   └── mask_detector.h5      # Trained weights (generated)
├── scripts/
│   └── bootstrap_model.py    # Quick-start model setup
├── utils/
│   └── image_utils.py        # Image preprocessing
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   └── js/main.js
└── data/                     # Training dataset (optional)
    ├── with_mask/
    └── without_mask/
```

## Setup

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset & build pre-trained MobileNetV2 model
py -3.12 scripts/download_pretrained.py

# 4. Run the app (use Python 3.12 for TensorFlow)
py -3.12 app.py
```

Open **http://localhost:5000** in your browser.

## Pre-trained Model

The project ships a **MobileNetV2 transfer-learning classifier** trained on the
[Kaggle Face Mask Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset).

| Property | Value |
|---|---|
| Backbone | MobileNetV2 (ImageNet weights, frozen) |
| Head | GlobalAveragePooling → Dropout → Dense(128) → Sigmoid |
| Input | 224 × 224 RGB |
| Output | Mask probability (0 = no mask, 1 = mask) |
| Weights | `model/mask_detector.h5` |

### One-command setup

```bash
py -3.12 -m pip install -r requirements.txt
py -3.12 scripts/download_pretrained.py
py -3.12 scripts/verify_model.py
```

> **Note:** TensorFlow supports Python 3.10–3.12 only. Use `py -3.12` on Windows if your default Python is 3.13+.

## Training Your Own Model

Place images in:

```
data/with_mask/      # faces wearing masks
data/without_mask/   # faces without masks
```

Then run:

```bash
python train_model.py --epochs 15
```

## API

**POST** `/api/predict`

- Multipart: `image` file field
- JSON: `{ "image": "data:image/jpeg;base64,..." }`

Response:

```json
{
  "label": "Mask",
  "confidence": 94.52,
  "probability": 0.9452
}
```

## Tech Stack

- **Backend:** Python Flask
- **AI:** TensorFlow / Keras (MobileNetV2)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
