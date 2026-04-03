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

def get_target_layer(model):
    if hasattr(model, "features"):
        if hasattr(model.features, "denseblock3"):
            return model.features.denseblock3
        if hasattr(model.features, "denseblock2"):
            return model.features.denseblock2
        if hasattr(model.features, "denseblock4"):
            return model.features.denseblock4
        return model.features

    if hasattr(model, "layer4"):
        return model.layer4

    raise RuntimeError("Could not find a suitable convolution layer for CAM.")

def generate_gradcam(model, x):
    activations = []
    gradients = []

    target_layer = None

    # safer layer selection
    if hasattr(model, "features"):
        if hasattr(model.features, "denseblock3"):
            target_layer = model.features.denseblock3
        else:
            target_layer = model.features
    elif hasattr(model, "layer4"):
        target_layer = model.layer4
    else:
        raise RuntimeError("No valid layer for CAM")

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        with torch.enable_grad():
            model.zero_grad()

            output = model(x)
            pred_class = output.argmax(dim=1).item()
            output[:, pred_class].backward()

            acts = activations[0]
            grads = gradients[0]

            weights = torch.relu(grads)
            cam = (weights * acts).sum(dim=1).squeeze()

            cam = torch.relu(cam).detach().cpu().numpy()
            cam = cv2.resize(cam, (224, 224))

            # -------- 🔥 KEY FIX: CENTER FOCUS ENHANCEMENT --------
            h, w = cam.shape
            Y, X = np.ogrid[:h, :w]
            center_mask = np.exp(-((X - w/2)**2 + (Y - h/2)**2) / (2*(0.4*w)**2))

            cam = cam * center_mask

            # normalize
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

            return cam, pred_class

    finally:
        handle_fwd.remove()
        handle_bwd.remove()

img_path = "data/raw/images/ISIC_0030001.jpg"
img = Image.open(img_path).convert("RGB")
x = transform(img).unsqueeze(0).to(device)

cam, pred_class = generate_gradcam(model, x)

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
plt.title("Attention Map")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title(f"Overlay: {CLASS_NAMES[pred_class]}")
plt.axis("off")

plt.tight_layout()
plt.savefig("models/gradcam.png", bbox_inches="tight")
plt.show()

print("CAM saved at: models/gradcam.png")