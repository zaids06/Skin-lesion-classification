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
    0: "Actinic keratoses / Intraepithelial carcinoma (akiec)",
    1: "Basal cell carcinoma (bcc)",
    2: "Benign keratosis-like lesions (bkl)",
    3: "Dermatofibroma (df)",
    4: "Melanoma (mel)",
    5: "Melanocytic nevi (nv)",
    6: "Vascular lesions (vasc)"
}

SHORT_NAMES = {
    0: "akiec",
    1: "bcc",
    2: "bkl",
    3: "df",
    4: "mel",
    5: "nv",
    6: "vasc"
}

device = "cuda" if torch.cuda.is_available() else "cpu"

model = get_model()
model.load_state_dict(torch.load("models/model.pth", map_location=device))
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
        top_probs, top_idxs = torch.topk(probs, 3)

    st.subheader("Prediction")
    st.write(f"**Primary Prediction:** {CLASS_NAMES[pred]}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    st.subheader("Top 3 Predictions")
    for i in range(3):
        idx = top_idxs[0, i].item()
        prob = top_probs[0, i].item() * 100
        st.write(f"{i+1}. {CLASS_NAMES[idx]} — {prob:.2f}%")

    st.subheader("Recommendation")
    if SHORT_NAMES[pred] == "mel":
        st.error("High-risk prediction: possible melanoma. Immediate dermatologist consultation is recommended.")
    elif SHORT_NAMES[pred] in ["bcc", "akiec"]:
        st.warning("Potentially suspicious lesion. Dermatology review is recommended.")
    elif SHORT_NAMES[pred] in ["bkl", "df", "vasc"]:
        st.info("Moderate/low-risk lesion type predicted. Clinical confirmation is still advised.")
    elif SHORT_NAMES[pred] == "nv":
        st.success("Likely benign lesion. Continue monitoring, but consult a dermatologist for confirmation if needed.")

    cam = generate_gradcam(model, x)

    orig = np.array(img.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * orig + 0.4 * heatmap)

    st.subheader("Model Attention (Grad-CAM)")
    st.image(overlay, caption="Highlighted Region of Interest", use_container_width=True)
