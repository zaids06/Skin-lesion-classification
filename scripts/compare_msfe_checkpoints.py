
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import confusion_matrix, recall_score

from src.dataset import SkinDataset
from src.model_msfe_cbam import EfficientNetB4MSFECBAM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

val = pd.read_csv(ROOT / "results_msfe_cbam/val_split.csv")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = SkinDataset(
    val, str(ROOT / "data/raw/images"), transform
)

loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

checkpoints = [
    "msfe_cbam_best.pth",
    "msfe_cbam_lr_best.pth"
]

for filename in checkpoints:
    print(f"\nEvaluating: {filename}")

    model = EfficientNetB4MSFECBAM(
        cbam_checkpoint=str(ROOT / "models/cbam_clean_best.pth")
    ).to(device)

    state = torch.load(
        ROOT / "models" / filename,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state, strict=True)
    model.eval()

    actual, predicted = [], []

    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device))
            preds = outputs.argmax(dim=1)

            predicted.extend(preds.cpu().tolist())
            actual.extend(labels.tolist())

    print("Validation Accuracy:",
          f"{accuracy_score(actual, predicted)*100:.2f}%")

    print("Balanced Accuracy:",
          f"{balanced_accuracy_score(actual, predicted)*100:.2f}%")

    recalls = recall_score(
        actual, predicted, labels=[0, 1, 2],
        average=None, zero_division=0
    )

    for name, value in zip(
        ["Benign", "Non-melanoma", "Melanoma"], recalls
    ):
        print(f"{name} Recall: {value*100:.2f}%")

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1, 2]))
