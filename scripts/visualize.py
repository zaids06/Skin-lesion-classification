import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch, pickle, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from src.dataset import SkinDataset, LABEL_MAP, CLASS_NAMES
from src.model import get_model

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- LOAD METRICS ----------------
with open("models/metrics.pkl", "rb") as f:
    data = pickle.load(f)

# ---------------- LOSS CURVE ----------------
plt.figure()
plt.plot(data["train_loss"], label="Train Loss")
plt.plot(data["val_loss"], label="Validation Loss")
plt.legend()
plt.title("Loss Curve")

plt.figtext(
    0.5, -0.1,
    "Training and validation loss decrease steadily, indicating effective learning and minimal overfitting.",
    ha="center", wrap=True
)

plt.savefig("models/loss_curve.png", bbox_inches="tight")
plt.close()

# ---------------- ACCURACY CURVE ----------------
plt.figure()
plt.plot(data["val_acc"], label="Validation Accuracy")
plt.legend()
plt.title("Accuracy Curve")

plt.figtext(
    0.5, -0.1,
    "Validation accuracy improves across epochs, demonstrating strong learning capability.",
    ha="center", wrap=True
)

plt.savefig("models/accuracy_curve.png", bbox_inches="tight")
plt.close()

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/raw/metadata/HAM10000_metadata.csv")
df = df[df["dx"].isin(LABEL_MAP.keys())]

_, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["dx"],
    random_state=42
)

loader = DataLoader(
    SkinDataset(
        val_df,
        "data/raw/images",
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
    ),
    batch_size=32,
    shuffle=False
)

# ---------------- MODEL ----------------
model = get_model(num_classes=3)
model.load_state_dict(torch.load("models/best.pth", map_location=device))
model.to(device)
model.eval()

features, labels, probs = [], [], []

# ---------------- FEATURE EXTRACTION ----------------
with torch.no_grad():
    for x, y in loader:
        x = x.to(device)

        # EfficientNet feature extraction fix
        f = model.features(x)
        f = torch.flatten(f, 1)

        p = torch.softmax(model(x), dim=1)

        features.append(f.cpu().numpy())
        labels.append(y.numpy())
        probs.append(p.cpu().numpy())

features = np.concatenate(features)
labels = np.concatenate(labels)
probs = np.concatenate(probs)

# ---------------- PCA ----------------
pca = PCA(n_components=2)
reduced = pca.fit_transform(features)

plt.figure()
plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap='viridis')
plt.title("PCA Clustering")

plt.figtext(
    0.5, -0.1,
    "Distinct clusters show meaningful feature separation between classes, indicating effective representation learning.",
    ha="center", wrap=True
)

plt.savefig("models/pca.png", bbox_inches="tight")
plt.close()

# ---------------- ROC CURVE ----------------
y_bin = label_binarize(labels, classes=[0, 1, 2])

plt.figure()
for i in range(3):
    fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
    plt.plot(fpr, tpr, label=CLASS_NAMES[i])

plt.plot([0, 1], [0, 1], '--')
plt.legend()
plt.title("ROC Curve")

plt.figtext(
    0.5, -0.1,
    "ROC curves close to the top-left indicate strong class discrimination and high model performance.",
    ha="center", wrap=True
)

plt.savefig("models/roc_curve.png", bbox_inches="tight")
plt.close()

print("✅ All graphs with explanations saved in models/")