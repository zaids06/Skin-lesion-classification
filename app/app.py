import sys
import os

# Fix import path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

from src.model import get_model

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Clinical Skin Lesion Classification System",
    page_icon="🩺",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}
.title-box {
    background: linear-gradient(90deg, #0f172a, #1e3a8a);
    padding: 1.2rem 1.5rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1rem;
}
.subtle-text {
    color: #cbd5e1;
    font-size: 0.95rem;
}
.metric-card {
    background: white;
    padding: 1rem 1.1rem;
    border-radius: 14px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
    border: 1px solid #e5e7eb;
    margin-bottom: 0.8rem;
}
.section-card {
    background: white;
    padding: 1rem 1.2rem;
    border-radius: 16px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
    border: 1px solid #e5e7eb;
    margin-bottom: 1rem;
}
.prediction-box {
    font-size: 1.05rem;
    font-weight: 600;
    color: #0f172a;
}
.small-note {
    font-size: 0.85rem;
    color: #475569;
}
</style>
""", unsafe_allow_html=True)

# ---------------- CONFIG ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["Benign", "Non-melanoma", "Melanoma"]

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = get_model(num_classes=3)
    model.load_state_dict(
        torch.load("models/best.pth", map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()
    return model

model = load_model()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- LESION ROI FUNCTION ----------------
def generate_lesion_roi(img_pil):
    img = np.array(img_pil.resize((224, 224)))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    blur = cv2.GaussianBlur(l, (7, 7), 0)
    score = 255 - blur

    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    cam = mask.astype(np.float32) / 255.0
    cam = cv2.GaussianBlur(cam, (31, 31), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    return cam

# ---------------- HELPERS ----------------
def get_risk_label(pred):
    if pred == 2:
        return "High Risk"
    elif pred == 1:
        return "Suspicious"
    return "Low Risk"

def get_interpretation(pred):
    if pred == 2:
        return (
            "High-risk lesion pattern detected, consistent with the melanoma class. "
            "Priority diagnostic review and clinical correlation are recommended."
        )
    elif pred == 1:
        return (
            "Suspicious lesion pattern detected, consistent with the non-melanoma class. "
            "Correlate with dermoscopic and clinical findings."
        )
    return (
        "Lesion classified as benign. Clinical correlation is still advised "
        "to confirm the assessment."
    )

# ---------------- HEADER ----------------
st.markdown("""
<div class="title-box">
    <h2 style="margin-bottom: 0.2rem;">🩺 Clinical Skin Lesion Classification System</h2>
    <div class="subtle-text">
        AI-assisted classification of dermoscopic images with prediction confidence and lesion-region visualization
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("System Info")
    st.write(f"**Device:** {device.upper()}")
    st.write("**Model:** DenseNet-based classifier")
    st.write("**Classes:** Benign / Non-melanoma / Melanoma")
    st.markdown("---")
    st.caption("This tool is intended for clinical decision support.")

# ---------------- FILE UPLOAD ----------------
file = st.file_uploader("Upload dermoscopic image", type=["jpg", "jpeg", "png"])

if file is not None:
    img = Image.open(file).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred].item() * 100
        top_probs, top_idxs = torch.topk(probs, min(3, probs.shape[1]))

    cam = generate_lesion_roi(img)

    orig = np.array(img.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * orig + 0.4 * heatmap)

    # ---------------- MAIN LAYOUT ----------------
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Input Image")
        st.image(img, caption="Uploaded dermoscopic image", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Lesion ROI Highlight")
        st.image(overlay, caption="Lesion-region visualization overlay", use_container_width=True)
        st.markdown(
            '<div class="small-note">This overlay highlights the lesion region to support visual assessment.</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Primary Output")
        st.markdown(
            f'<div class="prediction-box">Prediction: {CLASS_NAMES[pred]}</div>',
            unsafe_allow_html=True
        )

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Confidence", f"{confidence:.2f}%")
        with c2:
            st.metric("Risk Category", get_risk_label(pred))
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Top Predictions")
        for i in range(top_idxs.shape[1]):
            idx = top_idxs[0, i].item()
            prob = top_probs[0, i].item() * 100
            st.progress(int(round(prob)))
            st.write(f"**{i+1}. {CLASS_NAMES[idx]}** — {prob:.2f}%")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Clinical Interpretation")
        interpretation = get_interpretation(pred)

        if pred == 2:
            st.error(interpretation)
        elif pred == 1:
            st.warning(interpretation)
        else:
            st.success(interpretation)

        st.markdown(
            '<div class="small-note">Use this output alongside dermoscopic examination and clinician judgment.</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.info("Upload a dermoscopic image to begin analysis.")

# ---------------- FOOTER ----------------
st.markdown("---")