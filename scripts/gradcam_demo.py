import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from src.model import get_model

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

device = "cuda" if torch.cuda.is_available() else "cpu"

model = get_model()
model.load_state_dict(torch.load("models/model.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

image_path = "data/raw/images/ISIC_0030001.jpg"

pil_img = Image.open(image_path).convert("RGB")
input_tensor = transform(pil_img).unsqueeze(0).to(device)

# ---- Manual DenseNet forward for Grad-CAM ----
# 1) Feature extraction
features = model.features(input_tensor)

# retain gradients on the feature map
features.retain_grad()

# 2) IMPORTANT: non-inplace ReLU
activated = torch.relu(features)

# 3) Global average pooling
pooled = F.adaptive_avg_pool2d(activated, (1, 1))

# 4) Flatten
flattened = torch.flatten(pooled, 1)

# 5) Classifier
output = model.classifier(flattened)

pred_class = output.argmax(dim=1).item()

model.zero_grad()
output[:, pred_class].backward()

# Gradients and activations
grads = features.grad              # [1, C, H, W]
acts = features.detach()           # [1, C, H, W]

# Channel-wise weights
weights = grads.mean(dim=(2, 3), keepdim=True)

# Weighted sum of channels
cam = (weights * acts).sum(dim=1).squeeze()

# ReLU and normalize
cam = torch.relu(cam).cpu().numpy()
cam = cv2.resize(cam, (224, 224))
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

# Original image resized
orig = np.array(pil_img.resize((224, 224)))

# Heatmap
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# Overlay
overlay = np.uint8(0.6 * orig + 0.4 * heatmap)

print("Predicted class:", CLASS_NAMES[pred_class])

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(orig)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cam, cmap="jet")
plt.title("Grad-CAM")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title(f"Overlay: {CLASS_NAMES[pred_class]}")
plt.axis("off")

plt.tight_layout()
plt.show()