import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from src.model import get_model

CLASS_NAMES = {
    0: "Benign",
    1: "Non-melanoma",
    2: "Melanoma"
}

SHORT_NAMES = {
    0: "benign",
    1: "non_melanoma",
    2: "melanoma"
}

device = "cuda" if torch.cuda.is_available() else "cpu"

model = get_model(num_classes=3)
model.load_state_dict(torch.load("models/model_3class_best_acc.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def generate_gradcam(model, x):
    features = model.features(x)
    features.retain_grad()

    activated = torch.relu(features)
    pooled = F.adaptive_avg_pool2d(activated, (1, 1))
    flattened = torch.flatten(pooled, 1)
    output = model.classifier(flattened)

    pred_class = output.argmax(dim=1).item()

    model.zero_grad()
    output[:, pred_class].backward()

    grads = features.grad
    acts = features.detach()

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1).squeeze()
    cam = torch.relu(cam).detach().cpu().numpy()

    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    return cam

st.title("Skin Lesion Classifier")
st.write("Upload a dermoscopic skin image to get class prediction, recommendation, and Grad-CAM explanation.")

file = st.file_uploader("Upload skin image", type=["jpg", "jpeg", "png"])

if file is not None:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred].item() * 100
        top_probs, top_idxs = torch.topk(probs, min(3, probs.shape[1]))

    st.subheader("Prediction")
    st.write(f"**Primary Prediction:** {CLASS_NAMES[pred]}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    st.subheader("Top Predictions")
    for i in range(top_idxs.shape[1]):
        idx = top_idxs[0, i].item()
        prob = top_probs[0, i].item() * 100
        st.write(f"{i+1}. {CLASS_NAMES[idx]} — {prob:.2f}%")

    st.subheader("Recommendation")
    if SHORT_NAMES[pred] == "melanoma":
        st.error("High-risk prediction: possible melanoma. Immediate dermatologist consultation is recommended.")
    elif SHORT_NAMES[pred] == "non_melanoma":
        st.warning("Suspicious lesion detected. Dermatology review is recommended.")
    else:
        st.success("Likely benign lesion. Clinical confirmation is still advised.")

    cam = generate_gradcam(model, x)

    orig = np.array(img.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * orig + 0.4 * heatmap)

    st.subheader("Model Attention (Grad-CAM)")
    st.image(overlay, caption="Highlighted Region of Interest", use_container_width=True)

    st.caption("This system is for academic decision support only and not a substitute for professional medical diagnosis.")