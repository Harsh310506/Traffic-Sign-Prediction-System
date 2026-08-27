from pathlib import Path

import json

import torch
from flask import Flask, jsonify, render_template, send_from_directory
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from model import TrafficSignCNN


BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "input_images"
MODEL_PATH = BASE_DIR / "serialized_data" / "model.pt"
LABEL_PATH = BASE_DIR / "DataProfiling" / "label_names.json"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm"}

app = Flask(__name__)


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = TrafficSignCNN(43)
    classifier.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    classifier.to(device)
    classifier.eval()
    return classifier, device


model, device = load_model()
with LABEL_PATH.open(encoding="utf-8") as label_file:
    label_names = json.load(label_file)

image_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])


def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = image_transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]
        top_probabilities, top_indices = torch.topk(probabilities, 3)

    top_predictions = [
        {
            "class_index": int(index),
            "label": label_names[str(int(index) + 1)],
            "confidence": round(float(probability) * 100, 2),
        }
        for probability, index in zip(top_probabilities, top_indices)
    ]
    return {
        "prediction": top_predictions[0],
        "top_predictions": top_predictions,
    }


@app.get("/")
def dashboard():
    return render_template("index.html")


@app.get("/api/predictions")
def predictions():
    IMAGE_DIR.mkdir(exist_ok=True)
    results = []
    errors = []

    for image_path in sorted(IMAGE_DIR.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            result = predict_image(image_path)
            results.append({
                "filename": image_path.name,
                "url": f"/images/{image_path.name}",
                **result,
            })
        except (UnidentifiedImageError, OSError, RuntimeError) as error:
            errors.append({"filename": image_path.name, "message": str(error)})

    return jsonify({
        "folder": str(IMAGE_DIR),
        "device": str(device),
        "count": len(results),
        "results": results,
        "errors": errors,
    })


@app.get("/images/<path:filename>")
def image_file(filename):
    return send_from_directory(IMAGE_DIR, filename)


if __name__ == "__main__":
    IMAGE_DIR.mkdir(exist_ok=True)
    app.run(host="127.0.0.1", port=5000, debug=False)
