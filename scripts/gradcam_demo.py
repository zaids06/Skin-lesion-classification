import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from src.model import get_model

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

CLASS_NAMES = ["Benign", "Non-melanoma", "Melanoma"]

model = get_model(num_classes=3)
model.load_state_dict(torch.load("models/best.pth", map_location=device, weights_only=True))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def generate_lesion_roi(img_pil):
    img = np.array(img_pil.resize((224, 224)))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Convert to LAB for better lesion/skin separation
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Lesions are often darker than surrounding skin
    blur = cv2.GaussianBlur(l, (7, 7), 0)

    # Invert darkness map so darker lesion -> higher score
    score = 255 - blur

    # Otsu threshold
    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Clean noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Keep largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Smooth map for heatmap-like appearance
    mask_float = mask.astype(np.float32) / 255.0
    cam = cv2.GaussianBlur(mask_float, (31, 31), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    return cam

img_path = "data/raw/images/ISIC_0030001.jpg"
img = Image.open(img_path).convert("RGB")

x = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(x)
    pred_class = output.argmax(dim=1).item()

cam = generate_lesion_roi(img)

orig = np.array(img.resize((224, 224)))
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
overlay = np.uint8(0.6 * orig + 0.4 * heatmap)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(orig)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cam, cmap="jet")
plt.title("Lesion ROI Map")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title(f"Overlay: {CLASS_NAMES[pred_class]}")
plt.axis("off")

plt.tight_layout()
plt.savefig("models/gradcam.png", bbox_inches="tight")
plt.show()

print("ROI map saved at: models/gradcam.png")