import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import numpy as np

# ---------------------------
# DEVICE
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------------------
# LOAD CLASS LABELS
# ---------------------------
with open(
    r"C:\Users\ahame\OneDrive\Documents\chatbot\output\class_labels.json",
    "r"
) as f:
    class_names = json.load(f)

num_classes = len(class_names)

# ---------------------------
# LOAD MODEL (MobileNetV2)
# ---------------------------
model = models.mobilenet_v2(weights=None)

model.classifier = nn.Sequential(
    nn.Linear(model.last_channel, 256),
    nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(256, num_classes)
)

model.load_state_dict(
    torch.load(
        r"C:\Users\ahame\OneDrive\Documents\chatbot\output\skin_disease_model.pth",
        map_location=device
    )
)

model = model.to(device)
model.eval()

# ---------------------------
# IMAGE TRANSFORM
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------------------
# LOAD IMAGE
# ---------------------------
img_path = r"C:\Users\ahame\OneDrive\Pictures\Saved Pictures\test_img1.jpeg"

img = Image.open(img_path).convert("RGB")
img_tensor = transform(img).unsqueeze(0).to(device)

# ---------------------------
# PREDICTION
# ---------------------------
with torch.no_grad():
    outputs = model(img_tensor)
    probs = torch.softmax(outputs, dim=1)

confidence, predicted_idx = torch.max(probs, dim=1)

predicted_class = class_names[predicted_idx.item()]
confidence = confidence.item() * 100

# ---------------------------
# OUTPUT
# ---------------------------
print("Disease:", predicted_class)
print("Confidence:", round(confidence, 2), "%")
