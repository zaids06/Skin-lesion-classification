import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.dataset import SkinDataset, LABEL_MAP_3CLASS
from src.model import get_model

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

df = pd.read_csv("data/raw/metadata/HAM10000_metadata.csv")
df = df[df["dx"].isin(LABEL_MAP_3CLASS.keys())].reset_index(drop=True)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["dx"]
)

train_dataset = SkinDataset(train_df, "data/raw/images", train_transform)
val_dataset = SkinDataset(val_df, "data/raw/images", val_transform)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

train_loader = DataLoader(
    train_dataset,
    batch_size=32 if device == "cuda" else 8,
    shuffle=True,
    num_workers=0,
    pin_memory=(device == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32 if device == "cuda" else 8,
    shuffle=False,
    num_workers=0,
    pin_memory=(device == "cuda")
)

mapped_labels = df["dx"].map(LABEL_MAP_3CLASS).values
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(mapped_labels),
    y=mapped_labels
)
class_weights = torch.tensor(class_weights, dtype=torch.float)

# soften class weights to avoid overpredicting cancer too aggressively
class_weights = class_weights / class_weights.sum()
class_weights = class_weights * 3.0
class_weights = class_weights.to(device)

print("Class Weights:", class_weights)

model = get_model(num_classes=3).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

best_val_loss = float("inf")
best_val_acc = 0.0

for epoch in range(15):
    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 50 == 0:
            print(f"Epoch {epoch+1}/15 | Train Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")

    train_loss = running_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss /= len(val_loader)
    val_acc = correct / total

    print(
        f"Epoch {epoch+1} completed | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "models/model_3class.pth")
        print("Best 3-class model saved (by val loss).")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "models/model_3class_best_acc.pth")
        print("Best 3-class model saved (by val acc).")

    scheduler.step()

print("Training finished.")
print(f"Best Val Loss: {best_val_loss:.4f}")
print(f"Best Val Acc: {best_val_acc:.4f}")