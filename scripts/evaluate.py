import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

from src.dataset import SkinDataset, LABEL_MAP_3CLASS, CLASS_NAMES_3
from src.model import get_model

transform = transforms.Compose([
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

val_dataset = SkinDataset(val_df, "data/raw/images", transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model = get_model(num_classes=3)
model.load_state_dict(torch.load("models/model_3class_best_acc.pth", map_location=device))
model.to(device)
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

acc = accuracy_score(all_labels, all_preds)
print(f"\nValidation Accuracy: {acc:.4f}\n")

print("Classification Report:")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES_3))

print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_preds))
