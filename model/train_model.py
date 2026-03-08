import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import json
import os

# ---------------- CONFIG ----------------
train_dir = r"C:\Users\ahame\OneDrive\Documents\chatbot\skin_disease\skin-disease-datasaet\train_set"
val_dir   = r"C:\Users\ahame\OneDrive\Documents\chatbot\skin_disease\skin-disease-datasaet\test_set"

img_size = 224
batch_size = 32
epochs = 50
lr = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------- TRANSFORMS ----------------
train_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---------------- DATA ----------------
train_data = datasets.ImageFolder(train_dir, transform=train_transform)
val_data   = datasets.ImageFolder(val_dir, transform=val_transform)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=batch_size, shuffle=False)

class_names = train_data.classes
num_classes = len(class_names)
print("Classes:", class_names)

# ---------------- MODEL ----------------
model = models.mobilenet_v2(weights="IMAGENET1K_V1")

# Freeze base layers
for param in model.features.parameters():
    param.requires_grad = False

# Unfreeze last 3 blocks
for param in model.features[-3:].parameters():
    param.requires_grad = True

# Replace classifier
model.classifier = nn.Sequential(
    nn.Linear(model.last_channel, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, num_classes)
)

model.to(device)

# ---------------- TRAINING SETUP ----------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=lr
)

scaler = GradScaler()

# ---------------- TRAIN LOOP ----------------
for epoch in range(epochs):
    model.train()
    running_loss, correct, total = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{epochs}] | Loss: {running_loss:.4f} | Train Acc: {train_acc:.2f}%")

# ---------------- VALIDATION ----------------
model.eval()
correct, total = 0, 0

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

val_acc = 100 * correct / total
print(f"Validation Accuracy: {val_acc:.2f}%")

# ---------------- SAVE ----------------
os.makedirs("output", exist_ok=True)

with open("output/class_labels.json", "w") as f:
    json.dump(class_names, f)

torch.save(model.state_dict(), "output/skin_disease_model2.pth")
print("✅ Model training completed and saved!")
