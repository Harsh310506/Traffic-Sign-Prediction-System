import json
import sys

import torch
from PIL import Image
from torchvision import transforms

from model import TrafficSignCNN


if len(sys.argv) != 2:
    print("Usage: python predict.py path\\to\\image.jpg")
    raise SystemExit(1)

image_path = sys.argv[1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TrafficSignCNN(43)
model.load_state_dict(
    torch.load("serialized_data/model.pt", map_location=device)
)
model.to(device)
model.eval()

with open("DataProfiling/label_names.json", encoding="utf-8") as file:
    label_names = json.load(file)

image = Image.open(image_path).convert("RGB")

image_tensor = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])(image).unsqueeze(0).to(device)

with torch.no_grad():
    probabilities = torch.softmax(model(image_tensor), dim=1)
    class_index = int(probabilities.argmax(dim=1).item())
    confidence = float(probabilities[0, class_index].item())

print("Predicted class:", class_index)
print("Traffic sign:", label_names[str(class_index + 1)])
print(f"Confidence: {confidence:.2%}")