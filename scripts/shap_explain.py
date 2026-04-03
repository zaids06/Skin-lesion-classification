import sys
import os

# ---------------- PATH FIX ----------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------- IMPORTS ----------------
import torch
import shap
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from src.model import get_model

# ---------------- DEVICE ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ---------------- MODEL ----------------
model = get_model(num_classes=3)
model.load_state_dict(torch.load("models/best.pth", map_location=device))
model.to(device)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- LOAD IMAGE ----------------
img_path = "data/raw/images/ISIC_0030001.jpg"  # change if needed
img = Image.open(img_path).convert("RGB")

x = transform(img).unsqueeze(0).to(device)

# ---------------- BACKGROUND ----------------
background = torch.randn(5, 3, 224, 224).to(device)

# ---------------- SHAP EXPLAINER ----------------
explainer = shap.GradientExplainer(model, background)

# ---------------- SHAP VALUES ----------------
shap_values = explainer.shap_values(x)

# ---------------- FIX SHAP SHAPE ----------------
sv = shap_values[0]  # first class
sv = np.transpose(sv, (0, 2, 3, 1))  # (1,224,224,3)

# ---------------- FIX IMAGE SHAPE ----------------
img_numpy = x.cpu().numpy().transpose(0, 2, 3, 1)

# ---------------- PLOT (FIXED) ----------------
shap.image_plot([sv], img_numpy, show=False)

# 🔥 IMPORTANT: capture correct figure
fig = plt.gcf()

# Add explanation BELOW image
fig.text(
    0.5, 0.02,
    "SHAP shows pixel-wise contributions highlighting regions that positively or negatively influence the model's prediction.",
    ha="center", wrap=True, fontsize=10
)

# Save correctly (no blank image)
fig.savefig("models/shap.png", bbox_inches="tight")

plt.show()

print("✅ SHAP output saved at: models/shap.png")