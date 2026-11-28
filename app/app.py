import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import torch
import numpy as np
import cv2
from html import escape
from PIL import Image

from src.ensemble_inference import FrozenSkinLesionEnsemble, CLASS_NAMES
from src.auth_db import (
    init_db,
    register_doctor,
    login_doctor,
    create_patient,
    search_patients,
    get_patient_by_code,
    save_report,
    get_reports_for_patient,
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Skin Lesion Application",
    page_icon="🩺",
    layout="wide"
)

# ---------------- INIT DB ----------------
init_db()

# ---------------- SESSION STATE ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "doctor" not in st.session_state:
    st.session_state.doctor = None
if "selected_patient_code" not in st.session_state:
    st.session_state.selected_patient_code = ""

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
html, body, [class*="css"]  {
    font-family: 'Segoe UI', sans-serif;
}

.main > div {
    padding-top: 1rem;
}

.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
    border-radius: 20px;
    padding: 1.4rem 1.6rem;
    color: white;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18);
}

.hero-title {
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}

.hero-sub {
    font-size: 0.98rem;
    color: #dbeafe;
}

.card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 1rem 1.1rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    margin-bottom: 1rem;
}

.card-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.8rem;
}

.small-muted {
    color: #64748b;
    font-size: 0.88rem;
}

.patient-chip {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1e3a8a;
    padding: 0.4rem 0.65rem;
    border-radius: 10px;
    font-size: 0.88rem;
    display: inline-block;
    margin: 0.15rem 0.25rem 0.15rem 0;
}

.metric-box {
    background: #f8fafc;
    border-radius: 14px;
    padding: 0.9rem;
    border: 1px solid #e2e8f0;
    text-align: center;
}

.metric-label {
    font-size: 0.85rem;
    color: #64748b;
}

.metric-value {
    font-size: 1.35rem;
    font-weight: 700;
    color: #0f172a;
}

.report-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 0.8rem 0.9rem;
    margin-bottom: 0.6rem;
}

.section-divider {
    margin-top: 0.4rem;
    margin-bottom: 0.6rem;
}

[data-testid="stSidebar"] {
    background: #0f172a;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.sidebar-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px;
    padding: 0.8rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------- FINAL FROZEN ENSEMBLE ----------------
# Loads only when an image is uploaded, so login and patient management work
# even if the locally stored model weights are temporarily unavailable.
@st.cache_resource(show_spinner="Loading final DenseNet121 + MSFE-CBAM ensemble...")
def load_ensemble():
    return FrozenSkinLesionEnsemble()

# IMPORTANT: normalized adjusted decision scores are not calibrated
# probabilities. 60% is an optional UI heuristic, not a clinical cut-off.
UNCERTAIN_SCORE_HEURISTIC = 0.60

# ---------------- ROI FUNCTION ----------------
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

def lesion_present_from_roi(cam, area_threshold=0.03, mean_threshold=0.08):
    active_area = (cam > 0.35).mean()
    mean_activation = cam.mean()
    lesion_found = not (active_area < area_threshold or mean_activation < mean_threshold)
    return lesion_found, active_area, mean_activation

def get_interpretation(pred):
    if pred == 2:
        return "High-risk lesion pattern detected, consistent with melanoma class. Recommend priority diagnostic review."
    elif pred == 1:
        return "Suspicious lesion pattern detected, consistent with the non-melanoma class. Correlate with dermoscopic and clinical findings."
    return "Lesion classified as benign. Clinical correlation is still advised to confirm the assessment."

def get_uncertain_interpretation():
    return (
        "Lesion region detected, but classification confidence is low. "
        "Please review clinically or use a clearer dermoscopic image."
    )

def get_risk_label(pred):
    if pred == 2:
        return "High Risk"
    elif pred == 1:
        return "Moderate Risk"
    return "Low Risk"

# ---------------- HEADER ----------------
def render_header(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-title">{title}</div>
        <div class="hero-sub">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------- AUTH SCREEN ----------------
def auth_screen():
    render_header(
        "🩺 Skin Lesion Application",
        "Doctor authentication, patient management, image analysis, and report storage"
    )

    col1, col2, col3 = st.columns([1, 1.2, 1])

    with col2:
        tab1, tab2 = st.tabs(["Login", "Register"])

        with tab1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">Doctor Login</div>', unsafe_allow_html=True)
            with st.form("login_form"):
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)

                if submitted:
                    ok, msg, doctor = login_doctor(email, password)
                    if ok:
                        st.session_state.logged_in = True
                        st.session_state.doctor = doctor
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
            st.markdown('</div>', unsafe_allow_html=True)

        with tab2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">Doctor Registration</div>', unsafe_allow_html=True)
            with st.form("register_form"):
                full_name = st.text_input("Full Name")
                email = st.text_input("Email", key="reg_email")
                password = st.text_input("Password", type="password", key="reg_pass")
                confirm = st.text_input("Confirm Password", type="password")
                submitted = st.form_submit_button("Register", use_container_width=True)

                if submitted:
                    if password != confirm:
                        st.error("Passwords do not match.")
                    elif len(password) < 6:
                        st.error("Password must be at least 6 characters.")
                    else:
                        ok, msg = register_doctor(full_name, email, password)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)
            st.markdown('</div>', unsafe_allow_html=True)

# ---------------- MAIN APP ----------------
def main_app():
    doctor = st.session_state.doctor

    render_header(
        "Skin Lesion Classification — Research Ensemble",
        f"Logged in as Dr. {escape(str(doctor['full_name']))} • DenseNet121 + MSFE-CBAM • research-only decision support"
    )

    # -------- SIDEBAR --------
    with st.sidebar:
        st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
        st.subheader("Doctor Panel")
        st.write(f"**Doctor:** {doctor['full_name']}")
        st.write(f"**Email:** {doctor['email']}")
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.doctor = None
            st.session_state.selected_patient_code = ""
            st.rerun()

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    left, center, right = st.columns([1.05, 1.2, 1.25], gap="large")

    # -------- LEFT COLUMN --------
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Create New Patient</div>', unsafe_allow_html=True)
        with st.form("patient_form"):
            patient_code = st.text_input("Patient Code")
            patient_name = st.text_input("Patient Name")
            age = st.number_input("Age", min_value=0, max_value=120, step=1)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            create_btn = st.form_submit_button("Create Patient", use_container_width=True)

            if create_btn:
                ok, msg = create_patient(patient_code, patient_name, int(age), gender)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Search Patient</div>', unsafe_allow_html=True)
        query = st.text_input("Search by patient code or name")
        if query:
            rows = search_patients(query)
            if rows:
                for row in rows:
                    if st.button(f"{row['patient_code']} — {row['full_name']}", key=f"pt_{row['id']}", use_container_width=True):
                        st.session_state.selected_patient_code = row["patient_code"]
                        st.rerun()
            else:
                st.info("No patient found.")
        st.markdown('</div>', unsafe_allow_html=True)

    # -------- CENTER COLUMN --------
    with center:
        selected_code = st.session_state.selected_patient_code
        if selected_code:
            patient = get_patient_by_code(selected_code)
            if patient:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">Patient Summary</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <span class="patient-chip">Code: {escape(str(patient['patient_code']))}</span>
                <span class="patient-chip">Name: {escape(str(patient['full_name']))}</span>
                <span class="patient-chip">Age: {escape(str(patient['age']))}</span>
                <span class="patient-chip">Gender: {escape(str(patient['gender']))}</span>
                """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">Past Reports</div>', unsafe_allow_html=True)
                reports = get_reports_for_patient(patient["id"])
                if reports:
                    for r in reports:
                        st.markdown(f"""
                        <div class="report-card">
                            <b>{escape(str(r['prediction']))}</b> • Stored score: {r['confidence']:.2f}% (check report method)<br>
                            <span class="small-muted">{escape(str(r['created_at']))} • by {escape(str(r['doctor_name']))}</span><br>
                            <span class="small-muted">{escape(str(r['recommendation']))}</span>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No past reports available.")
                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">Patient Summary</div>', unsafe_allow_html=True)
            st.info("Select a patient to view patient data and reports.")
            st.markdown('</div>', unsafe_allow_html=True)

    # -------- RIGHT COLUMN --------
    with right:
        selected_code = st.session_state.selected_patient_code
        if selected_code:
            patient = get_patient_by_code(selected_code)
            if patient:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">Analyze Image</div>', unsafe_allow_html=True)

                st.caption("Final frozen ensemble: DenseNet121 (300×300) + EfficientNet-B4/MSFE/CBAM (224×224). Scores are not calibrated probabilities.")
                file = st.file_uploader("Upload dermoscopic image", type=["jpg", "jpeg", "png"])

                if file is not None:
                    img = Image.open(file).convert("RGB")
                    try:
                        ensemble = load_ensemble()
                        result = ensemble.predict(img)
                    except (FileNotFoundError, RuntimeError, OSError) as exc:
                        st.error(f"Final ensemble could not be loaded or evaluated: {exc}")
                        st.info("Verify both final .pth checkpoints are present in the local models folder. The old CBAM checkpoint must NOT be used as a substitute.")
                        st.stop()

                    pred = result["class_index"]
                    scores = result["adjusted_scores"]
                    display_score = float(scores[pred] * 100.0)
                    ranked_indices = np.argsort(scores)[::-1]
                    # Heuristic warning is separate from the model's prediction.
                    score_flag = float(scores[pred]) < UNCERTAIN_SCORE_HEURISTIC

                    cam = generate_lesion_roi(img)
                    lesion_found, active_area, mean_activation = lesion_present_from_roi(cam)

                    orig = np.array(img.resize((224, 224)))
                    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                    overlay = np.uint8(0.6 * orig + 0.4 * heatmap)

                    img_col1, img_col2 = st.columns(2)
                    with img_col1:
                        st.image(img, caption="Uploaded Image", use_container_width=True)
                    with img_col2:
                        st.image(overlay, caption="Lesion ROI Highlight", use_container_width=True)

                    # The ROI check is a separate unvalidated image-quality
                    # heuristic. It does not change the frozen model weights.
                    if not lesion_found:
                        st.metric("Primary Prediction", "ROI check inconclusive")
                        st.metric("Adjusted score", "N/A")
                        st.metric("Application Category", "Manual review")
                        st.warning(
                            "The heuristic ROI check did not find a clear lesion region. "
                            "Please use a focused dermoscopic image and review manually."
                        )
                        st.write("**ROI Quality Check**")
                        st.write(f"- Active ROI area: {active_area:.4f}")
                        st.write(f"- Mean ROI activation: {mean_activation:.4f}")
                    else:
                        prediction_label = CLASS_NAMES[pred]
                        risk_label = get_risk_label(pred)
                        recommendation = get_interpretation(pred)

                        met1, met2 = st.columns(2)
                        with met1:
                            st.metric("Ensemble Prediction", prediction_label)
                        with met2:
                            st.metric("Adjusted Decision Score", f"{display_score:.2f}%")
                        st.caption(
                            "The score is the normalized class-adjusted ensemble output; "
                            "it is NOT a calibrated probability or medical confidence."
                        )
                        st.metric("Application Category (not clinical risk)", risk_label)

                        st.write("**Class-specific adjusted scores**")
                        for rank, idx in enumerate(ranked_indices, start=1):
                            score_pct = float(scores[idx] * 100)
                            st.progress(int(round(score_pct)))
                            st.write(f"{rank}. **{CLASS_NAMES[idx]}** — {score_pct:.2f}%")

                        st.write("**Interpretation — research demonstration only**")
                        if score_flag:
                            st.warning(
                                "The top adjusted score is below the app's 60% display heuristic; "
                                "the classifier still predicts the class shown above. "
                                "This threshold is NOT medically validated."
                            )
                        if pred == 2:
                            st.error(recommendation)
                        elif pred == 1:
                            st.warning(recommendation)
                        else:
                            st.info(recommendation)
                        st.caption(
                            "This system is for retrospective research demonstration, "
                            "not diagnosis, triage, or exclusion of cancer."
                        )

                        if st.button("Save Report", use_container_width=True):
                            save_report(
                                doctor_id=doctor["id"],
                                patient_id=patient["id"],
                                prediction=prediction_label,
                                # Legacy database column is named 'confidence'.
                                # New rows store *adjusted score* instead.
                                confidence=display_score,
                                recommendation=(
                                    "FINAL ENSEMBLE | Adjusted decision score (NOT calibrated "
                                    "probability/confidence). " + recommendation
                                ),
                            )
                            st.success("Research demonstration report saved.")
                            st.rerun()

                else:
                    st.info("Upload an image to begin analysis.")

                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">Analyze Image</div>', unsafe_allow_html=True)
            st.info("Select a patient first to upload an image and generate a report.")
            st.markdown('</div>', unsafe_allow_html=True)

# ---------------- ROUTER ----------------
if not st.session_state.logged_in:
    auth_screen()
else:
    main_app()