import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B0_Weights
from torch.utils.data import DataLoader
import json
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dir = r"C:\Users\ahame\OneDrive\Documents\chatbot\skin_disease\skin-disease-datasaet\test_set"

test_dataset = datasets.ImageFolder(
    root=test_dir,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

with open(r"C:\Users\ahame\OneDrive\Documents\chatbot\output\class_labels.json", "r") as f:
    trained_classes = json.load(f)

num_classes = len(trained_classes)

print("Model trained classes:", trained_classes)
print("Test set classes   :", test_dataset.class_to_idx)

torch.backends.cudnn.benchmark = True

model = models.mobilenet_v2(weights=None)

model.classifier = nn.Sequential(
    nn.Linear(model.last_channel, 256),   # classifier.0
    nn.ReLU(),                            # classifier.1
    nn.Dropout(p=0.5),                    # classifier.2
    nn.Linear(256, num_classes)           # classifier.3
)

model.load_state_dict(
    torch.load(
        r"C:\Users\ahame\OneDrive\Documents\chatbot\output\skin_disease_model2.pth",
        map_location=device
    )
)


model = model.to(device)
model.eval()

def main():
    y_true = []
    y_pred = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total * 100
    print(f"\nTest Accuracy: {accuracy:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=test_dataset.classes
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
