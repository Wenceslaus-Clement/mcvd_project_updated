# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : app.py (Premium Streamlit Clinical Dashboard)
# =====================================================

import os
import pickle
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from preprocessing import HemodynamicPreprocessorImproved
from feature_extraction import HemodynamicFeatureExtractorImproved

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="CMD Insight AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# PREMIUM GREEN UI / UX STYLING
# =====================================================
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: #f8faf9;
            color: #0f172a;
        }

        .block-container {
            padding-top: 2.4rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #064e3b 0%, #022c22 100%);
            border-right: 1px solid rgba(255,255,255,0.12);
        }

        section[data-testid="stSidebar"] * {
            color: #ffffff !important;
        }

        .sidebar-logo {
            border: 1px solid rgba(255,255,255,0.18);
            border-radius: 24px;
            padding: 1rem;
            background: rgba(255,255,255,0.08);
            margin-bottom: 1rem;
        }

        .sidebar-title {
            font-size: 1.35rem;
            font-weight: 800;
            line-height: 1.15;
        }

        .sidebar-caption {
            font-size: 0.8rem;
            color: #d1fae5 !important;
            margin-top: 0.35rem;
        }

        .side-card {
            background: rgba(255,255,255,0.10);
            border: 1px solid rgba(255,255,255,0.15);
            border-radius: 18px;
            padding: 1rem;
            margin-top: 1rem;
        }

        .main-title {
            font-size: 1.82rem;
            font-weight: 800;
            color: #052e16;
            letter-spacing: -0.025em;
            line-height: 1.22;
            margin-bottom: 0.35rem;
        }

        .main-title span {
            color: #047857;
        }

        .main-subtitle {
            color: #475569;
            font-size: 1rem;
            line-height: 1.55;
            max-width: 1000px;
            margin-bottom: 1.1rem;
        }

        .top-pill {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
            background: #ecfdf5;
            color: #047857;
            border: 1px solid #bbf7d0;
            border-radius: 999px;
            padding: 0.48rem 0.8rem;
            font-weight: 800;
            font-size: 0.85rem;
            margin-left: 0.35rem;
        }

        .card {
            background: #ffffff;
            border: 1px solid #dce7df;
            border-radius: 20px;
            padding: 1.1rem 1.15rem;
            box-shadow: 0 12px 34px rgba(15, 23, 42, 0.06);
            margin-bottom: 1rem;
        }

        .soft-card {
            background: linear-gradient(135deg, #f0fdf4 0%, #ffffff 100%);
            border: 1px solid #bbf7d0;
            border-radius: 20px;
            padding: 1.1rem 1.15rem;
            box-shadow: 0 12px 34px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }

        .card-title {
            color: #064e3b;
            font-size: 1.15rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }

        .card-caption {
            color: #64748b;
            font-size: 0.9rem;
            line-height: 1.5;
            margin-bottom: 0.85rem;
        }

        .stepper {
            display: grid;
            grid-template-columns: repeat(6, 1fr);
            gap: 0.5rem;
            background: #ffffff;
            border: 1px solid #dce7df;
            border-radius: 20px;
            padding: 0.95rem;
            margin-bottom: 1rem;
            box-shadow: 0 12px 34px rgba(15, 23, 42, 0.05);
        }

        .step {
            text-align: center;
            color: #475569;
            font-size: 0.78rem;
            line-height: 1.35;
        }

        .step-number {
            width: 30px;
            height: 30px;
            border-radius: 50%;
            margin: 0 auto 0.35rem auto;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #e2e8f0;
            color: #334155;
            font-weight: 800;
        }

        .step-active .step-number {
            background: #16a34a;
            color: #ffffff;
            box-shadow: 0 8px 18px rgba(22, 163, 74, 0.28);
        }

        .section-label {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: #ecfdf5;
            color: #047857;
            border: 1px solid #bbf7d0;
            border-radius: 999px;
            padding: 0.35rem 0.7rem;
            font-weight: 800;
            font-size: 0.78rem;
            margin-bottom: 0.65rem;
        }

        .risk-low {
            background: linear-gradient(135deg, #ecfdf5 0%, #ffffff 100%);
            border: 1.5px solid #22c55e;
            border-radius: 22px;
            padding: 1.35rem;
            text-align: center;
        }

        .risk-medium {
            background: linear-gradient(135deg, #fffbeb 0%, #ffffff 100%);
            border: 1.5px solid #f59e0b;
            border-radius: 22px;
            padding: 1.35rem;
            text-align: center;
        }

        .risk-high {
            background: linear-gradient(135deg, #fef2f2 0%, #ffffff 100%);
            border: 1.5px solid #ef4444;
            border-radius: 22px;
            padding: 1.35rem;
            text-align: center;
        }

        .risk-heading {
            font-size: 1.45rem;
            font-weight: 900;
            color: #047857;
            margin-bottom: 0.35rem;
        }

        .risk-medium .risk-heading {
            color: #b45309;
        }

        .risk-high .risk-heading {
            color: #b91c1c;
        }

        .risk-text {
            color: #475569;
            font-size: 0.94rem;
            line-height: 1.5;
        }

        .success-strip {
            background: #ecfdf5;
            border: 1px solid #bbf7d0;
            border-radius: 14px;
            padding: 0.8rem 1rem;
            color: #065f46;
            font-weight: 700;
            margin: 0.8rem 0 1rem 0;
        }

        div[data-testid="stFileUploader"] {
            background: #ffffff;
            border: 1.5px dashed #86efac;
            border-radius: 18px;
            padding: 1rem;
        }

        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dce7df;
            border-radius: 16px;
            padding: 0.85rem;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: #ffffff;
            border: 1px solid #dce7df;
            border-radius: 999px;
            padding: 0.55rem 1rem;
            color: #334155;
        }

        .stTabs [aria-selected="true"] {
            background: #16a34a !important;
            color: #ffffff !important;
            border: 1px solid #16a34a !important;
        }

        h1, h2, h3 {
            color: #064e3b !important;
        }

        .small-text {
            color: #64748b;
            font-size: 0.88rem;
            line-height: 1.55;
        }

        .footer-note {
            color: #64748b;
            font-size: 0.82rem;
            line-height: 1.5;
            margin-top: 0.75rem;
        }

        /* Improved upload button visibility */
        div[data-testid="stFileUploader"] {
            background: #f0fdf4 !important;
            border: 2px dashed #16a34a !important;
            border-radius: 20px !important;
            padding: 1.25rem !important;
        }

        div[data-testid="stFileUploader"] button {
            background: #16a34a !important;
            color: #ffffff !important;
            border: 1px solid #15803d !important;
            border-radius: 12px !important;
            padding: 0.55rem 1.1rem !important;
            font-weight: 800 !important;
            box-shadow: 0 10px 22px rgba(22, 163, 74, 0.25) !important;
        }

        div[data-testid="stFileUploader"] button:hover {
            background: #15803d !important;
            color: #ffffff !important;
            border-color: #166534 !important;
        }

        .upload-helper {
            background: #ecfdf5;
            border: 1px solid #bbf7d0;
            color: #065f46;
            border-radius: 14px;
            padding: 0.75rem 0.9rem;
            font-size: 0.9rem;
            line-height: 1.55;
            margin-top: 0.85rem;
        }

        .top-header-wrap {
            margin-top: 0.35rem;
            margin-bottom: 0.85rem;
        }

        .main-title {
            margin-top: 0.1rem !important;
        }

        /* Metric visibility fix */
        div[data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid #dce7df !important;
            border-radius: 16px !important;
            padding: 0.85rem !important;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05) !important;
        }

        div[data-testid="stMetric"] * {
            color: #064e3b !important;
        }

        div[data-testid="stMetricLabel"] {
            color: #047857 !important;
            font-weight: 800 !important;
        }

        div[data-testid="stMetricValue"] {
            color: #052e16 !important;
            font-weight: 900 !important;
        }

        div[data-testid="stMetricDelta"] {
            color: #047857 !important;
        }

        /* Hide Streamlit default top bar and menu for a cleaner dashboard */
        header[data-testid="stHeader"] {
            display: none !important;
        }

        div[data-testid="stToolbar"] {
            display: none !important;
        }

        div[data-testid="stDecoration"] {
            display: none !important;
        }

        #MainMenu {
            visibility: hidden !important;
        }

        footer {
            visibility: hidden !important;
        }

        .model-info-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.75rem;
            margin-top: 0.65rem;
        }

        .model-info-item {
            background: #ffffff;
            border: 1px solid #dce7df;
            border-radius: 16px;
            padding: 0.85rem;
        }

        .model-info-label {
            color: #047857;
            font-weight: 800;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.2rem;
        }

        .model-info-value {
            color: #052e16;
            font-weight: 800;
            font-size: 0.98rem;
        }

        .clinical-note {
            background: #f0fdf4;
            border-left: 5px solid #16a34a;
            border-radius: 14px;
            padding: 0.9rem 1rem;
            color: #064e3b;
            font-size: 0.92rem;
            line-height: 1.55;
            margin-top: 0.8rem;
        }

        /* Download report section */
        .report-download-card {
            background: linear-gradient(135deg, #ecfdf5 0%, #ffffff 100%);
            border: 1.5px solid #86efac;
            border-radius: 18px;
            padding: 1rem 1.1rem;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }

        .report-download-title {
            color: #064e3b;
            font-weight: 900;
            font-size: 1.05rem;
            margin-bottom: 0.25rem;
        }

        .report-download-text {
            color: #475569;
            font-size: 0.9rem;
            line-height: 1.5;
            margin-bottom: 0.5rem;
        }

        div[data-testid="stDownloadButton"] button {
            background: #16a34a !important;
            color: #ffffff !important;
            border: 1px solid #15803d !important;
            border-radius: 12px !important;
            padding: 0.6rem 1.15rem !important;
            font-weight: 900 !important;
            box-shadow: 0 10px 22px rgba(22, 163, 74, 0.22) !important;
        }

        div[data-testid="stDownloadButton"] button:hover {
            background: #15803d !important;
            border-color: #166534 !important;
            color: #ffffff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def open_card(title, caption=None, soft=False):
    klass = "soft-card" if soft else "card"
    st.markdown(f'<div class="{klass}">', unsafe_allow_html=True)
    st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(
            f'<div class="card-caption">{caption}</div>', unsafe_allow_html=True
        )


def close_card():
    st.markdown("</div>", unsafe_allow_html=True)


def create_sample_ppg_csv():
    fs = 125
    duration = 20
    t = np.linspace(0, duration, fs * duration)
    rng = np.random.default_rng(42)

    ppg = (
        0.8 * np.sin(2 * np.pi * 1.2 * t)
        + 0.25 * np.sin(2 * np.pi * 2.4 * t + 0.6)
        + 0.05 * np.sin(2 * np.pi * 0.2 * t)
        + 0.03 * rng.normal(size=len(t))
    )

    ppg = (ppg - ppg.min()) / (ppg.max() - ppg.min())
    sample_df = pd.DataFrame({"PPG": ppg})
    return sample_df.to_csv(index=False).encode("utf-8")


def build_analysis_report(
    channel_name,
    signal_length,
    processed,
    feature_df,
    prediction,
    readable_prediction,
    proba,
    risk_label_map=None,
    top_shap_features=None,
    lime_df=None,
    counterfactual_df=None,
):
    buffer = io.StringIO()

    buffer.write("CMD Insight AI - Analysis Report\n")
    buffer.write("=================================\n\n")

    buffer.write("1. Signal Information\n")
    buffer.write(f"Detected channel: {channel_name}\n")
    buffer.write(f"Signal length: {signal_length} samples\n")
    buffer.write(f"Detected peaks: {len(processed.get('peaks', []))}\n")
    buffer.write(f"Signal quality score: {processed.get('quality', 0):.3f}\n\n")

    buffer.write("2. Prediction Summary\n")
    buffer.write(f"Predicted class: {prediction}\n")
    buffer.write(f"Interpretation: {readable_prediction}\n")
    if proba is not None:
        buffer.write("Probability scores:\n")
        for i, prob in enumerate(proba):
            class_label = (
                risk_label_map.get(i, f"Class {i}")
                if isinstance(risk_label_map, dict)
                else f"Class {i}"
            )
            buffer.write(f"  {class_label}: {float(prob):.6f}\n")
    buffer.write("\n")

    buffer.write("3. Extracted Hemodynamic Biomarkers\n")
    buffer.write(feature_df.to_string(index=False))
    buffer.write("\n\n")

    if top_shap_features is not None:
        buffer.write("4. Top SHAP Contributing Features\n")
        buffer.write(top_shap_features.to_string())
        buffer.write("\n\n")

    if lime_df is not None:
        buffer.write("5. LIME Local Explanation\n")
        buffer.write(lime_df.to_string(index=False))
        buffer.write("\n\n")

    if counterfactual_df is not None and not counterfactual_df.empty:
        buffer.write("6. Counterfactual Explanation\n")
        buffer.write(counterfactual_df.to_string(index=False))
        buffer.write("\n\n")
    else:
        buffer.write("6. Counterfactual Explanation\n")
        buffer.write(
            "No simple counterfactual change was found within the tested range.\n\n"
        )

    buffer.write("Disclaimer\n")
    buffer.write(
        "This report was generated by a research decision-support prototype. "
        "It is not a substitute for professional medical diagnosis, treatment, "
        "or clinical judgement.\n"
    )

    return buffer.getvalue().encode("utf-8")


def label(text):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def show_stepper(active=1):
    # Progress tracker removed to keep the dashboard clean and easy to understand.
    return


def show_risk_card(prediction, interpretation):
    pred_int = int(prediction)
    risk_class = "risk-low"

    if pred_int == 1:
        risk_class = "risk-medium"
    elif pred_int == 2:
        risk_class = "risk-high"

    st.markdown(
        f"""
        <div class="{risk_class}">
            <div class="risk-heading">{interpretation}</div>
            <div class="risk-text">
                This result is generated from the uploaded PPG waveform and extracted
                hemodynamic biomarkers. It should support, not replace, professional clinical judgement.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# =====================================================
# MODEL LOADING AND INPUT PREPARATION
# =====================================================
@st.cache_resource
def load_best_model():
    model_path = "models/best_microvascular_model.pkl"

    if not os.path.exists(model_path):
        st.error(
            "No trained model found. Please run `python modeling.py --synthetic` first."
        )
        return None

    with open(model_path, "rb") as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        return data

    return {
        "model": data,
        "feature_names": None,
        "selected_features": None,
        "imputer": None,
        "selector": None,
    }


def prepare_model_input(features, model_package):
    X_raw = pd.DataFrame([features])
    X_raw = X_raw.replace([np.inf, -np.inf], np.nan).fillna(0)

    original_feature_names = model_package.get("original_feature_names")
    selected_features = model_package.get("selected_features")
    feature_names = model_package.get("feature_names")
    imputer = model_package.get("imputer")
    selector = model_package.get("selector")

    if original_feature_names is not None:
        for col in original_feature_names:
            if col not in X_raw.columns:
                X_raw[col] = 0

        X_original = X_raw[original_feature_names]
        X_imputed = (
            imputer.transform(X_original) if imputer is not None else X_original.values
        )
        X_selected = (
            selector.transform(X_imputed) if selector is not None else X_imputed
        )

        final_columns = selected_features or feature_names
        if final_columns is None:
            final_columns = [f"feature_{i}" for i in range(X_selected.shape[1])]

        return pd.DataFrame(X_selected, columns=final_columns)

    if feature_names is not None:
        for col in feature_names:
            if col not in X_raw.columns:
                X_raw[col] = 0
        return X_raw[feature_names]

    return X_raw


# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-logo">
            <div class="sidebar-title">🫀 CMD Insight AI</div>
            <div class="sidebar-caption">Explainable. Predictive. Clinically Guided.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Navigation")
    st.markdown("🏠 **Dashboard**")
    st.markdown("📂 **Patient Analysis**")
    st.markdown("📊 **Clinical Results**")
    st.markdown("🧠 **Explainable AI**")
    st.markdown("⚙️ **System Information**")

    st.markdown("---")
    st.markdown("### How It Works")
    st.markdown("""
        1. Upload a PPG CSV file  
        2. Review signal quality  
        3. View extracted biomarkers  
        4. Check predicted CMD risk  
        5. Read the AI explanation
        """)

    st.markdown(
        """
        <div class="side-card">
            <b>Before You Begin</b><br><br>
            Ensure your CSV file contains one column named <b>PPG</b> or <b>Pleth</b>.
            Remove unrelated columns where possible and use a clean signal for more reliable analysis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="side-card">
            <b>Important Note</b><br><br>
            This application is a research decision-support prototype. It is not a substitute
            for professional medical diagnosis or treatment.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# HEADER
# =====================================================
top_left, top_right = st.columns([0.72, 0.28], gap="large")

with top_left:
    st.markdown(
        """
        <div class="top-header-wrap">
            <div class="main-title">CMD Insight AI <span>Clinical Dashboard</span></div>
            <div class="main-subtitle">
                Upload a PPG waveform, extract hemodynamic biomarkers, estimate microvascular disease risk,
                and understand the prediction using explainable AI outputs.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_right:
    st.markdown(
        """
        <div style="text-align:right; margin-top:0.35rem;">
            <span class="top-pill">● Ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# UPLOAD SECTION
# =====================================================
upload_col, tips_col = st.columns([0.58, 0.42], gap="large")

with upload_col:
    open_card(
        "Upload PPG Waveform", "Choose a CSV file that contains one PPG signal column."
    )
    uploaded_file = st.file_uploader(
        "Choose CSV File",
        type=["csv"],
        help="Upload a CSV file with a column named PPG or Pleth.",
    )
    st.markdown(
        '<div class="upload-helper"><b>Required column:</b> PPG or Pleth<br><b>Accepted file:</b> CSV waveform data</div>',
        unsafe_allow_html=True,
    )
    close_card()

with tips_col:
    open_card(
        "Before You Begin", "A clean signal gives a more reliable analysis.", soft=True
    )
    st.markdown("""
        ✅ Column name must be **PPG** or **Pleth**.  
        ✅ Use a clear waveform with enough samples.  
        ✅ Avoid empty rows and unrelated columns.
        """)
    close_card()


# =====================================================
# MAIN PIPELINE
# =====================================================
if uploaded_file is None:
    show_stepper(active=0)
    open_card(
        "Ready for Analysis",
        "Upload a PPG waveform CSV file to begin signal preprocessing, biomarker extraction, prediction, and explainability.",
    )
    st.info("Upload a CSV file containing a PPG or Pleth column to start the analysis.")
    close_card()
    st.stop()


show_stepper(active=1)

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"The uploaded file could not be read. Details: {str(e)}")
    st.stop()

if "Pleth" in df.columns:
    signal = df["Pleth"].values
    channel_name = "Pleth"
elif "PPG" in df.columns:
    signal = df["PPG"].values
    channel_name = "PPG"
else:
    st.error(
        "No PPG waveform column was found. Please upload a CSV file with a column named PPG or Pleth."
    )
    st.stop()

signal = pd.to_numeric(pd.Series(signal), errors="coerce")
signal = signal.replace([np.inf, -np.inf], np.nan).dropna().values

if len(signal) < 50:
    st.error(
        "The uploaded signal is too short for reliable analysis. Please upload a longer PPG waveform."
    )
    st.stop()

st.markdown(
    f'<div class="success-strip">Signal accepted. Detected channel: <b>{channel_name}</b>. Analysis is ready to continue.</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Signal Quality",
        "2. Biomarkers",
        "3. Risk Assessment",
        "4. Explainable AI",
        "5. Summary",
    ]
)


# =====================================================
# STEP 1: PREPROCESSING
# =====================================================
with tab1:
    open_card(
        "PPG Signal Quality Assessment",
        "The raw waveform is cleaned, denoised, and assessed before biomarker extraction.",
    )
    label("STEP 1: SIGNAL PREPROCESSING")

    try:
        pre = HemodynamicPreprocessorImproved(fs=125.0)
        processed = pre.preprocess(signal, name="uploaded_ppg")

        a, b, c = st.columns(3)
        with a:
            st.metric("Detected Channel", channel_name)
        with b:
            st.metric("Peaks Detected", len(processed["peaks"]))
        with c:
            st.metric("Signal Quality Score", f"{processed['quality']:.3f}")

        fig, ax = plt.subplots(figsize=(12, 4.2))
        ax.plot(processed["raw"], label="Raw Signal", alpha=0.45)
        ax.plot(processed["denoised"], label="Denoised Signal", linewidth=1.5)

        if len(processed["peaks"]) > 0:
            ax.scatter(
                processed["peaks"],
                processed["denoised"][processed["peaks"]],
                s=18,
                label="Detected Peaks",
            )

        ax.legend()
        ax.set_title("PPG Signal: Raw vs Denoised")
        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude")
        st.pyplot(fig)

        st.caption(
            "A cleaner signal improves feature extraction and supports more reliable prediction."
        )
    except Exception as e:
        st.error(f"Signal preprocessing failed. Details: {str(e)}")
        st.stop()

    close_card()


# =====================================================
# STEP 2: FEATURE EXTRACTION
# =====================================================
with tab2:
    open_card(
        "Extracted Hemodynamic Biomarkers",
        "The system derives physiological indicators associated with vascular function and microvascular risk.",
    )
    label("STEP 2: BIOMARKER EXTRACTION")

    try:
        extractor = HemodynamicFeatureExtractorImproved(fs=125.0)
        features = extractor.extract_features(processed, channel_name="uploaded_ppg")

        feature_df = pd.DataFrame([features])

        metric_candidates = [
            "augmentation_index",
            "reflection_index",
            "crest_time_ms",
            "stiffness_index",
            "heart_rate_bpm",
            "quality_score",
        ]
        available_metrics = [x for x in metric_candidates if x in feature_df.columns]

        if available_metrics:
            metric_cols = st.columns(min(3, len(available_metrics)))
            for i, col_name in enumerate(available_metrics[:3]):
                value = feature_df.iloc[0][col_name]
                try:
                    value = f"{float(value):.3f}"
                except Exception:
                    value = str(value)
                with metric_cols[i]:
                    st.metric(col_name.replace("_", " ").title(), value)

        st.dataframe(feature_df, width="stretch")
    except Exception as e:
        st.error(f"Feature extraction failed. Details: {str(e)}")
        st.stop()

    close_card()


# =====================================================
# STEP 3: MODEL PREDICTION
# =====================================================
model_package = load_best_model()

if model_package is None:
    st.warning("Model could not be loaded.")
    st.stop()

model = model_package.get("model")

if model is None:
    st.error("Invalid model package. No model was found inside the saved file.")
    st.stop()

try:
    X_input = prepare_model_input(features, model_package)
    prediction = model.predict(X_input.values)[0]

    risk_label_map = model_package.get("risk_label_mapping") or {
        0: "Low Risk / No Risk Detected",
        1: "Medium Risk",
        2: "High Risk / Possible Microvascular Dysfunction",
    }

    risk_label_map = {int(k): v for k, v in risk_label_map.items()}

    readable_prediction = risk_label_map.get(int(prediction), f"Class {prediction}")

    try:
        proba = model.predict_proba(X_input.values)[0]
    except Exception:
        proba = None

except Exception as e:
    st.error(f"Model prediction failed. Details: {str(e)}")
    st.stop()


with tab3:
    open_card(
        "Clinical Risk Assessment",
        "The trained model estimates CMD risk from the extracted hemodynamic biomarkers.",
    )
    label("STEP 3: RISK PREDICTION")

    show_risk_card(prediction, readable_prediction)

    st.markdown(
        """
        <div class="clinical-note">
            <b>About this prediction:</b> This output is intended to support clinical reasoning by showing
            the estimated CMD risk and the biomarkers that influenced the result. It should not be used
            as a standalone medical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if proba is not None:
        prob_df = pd.DataFrame(
            {
                "Risk Class": [
                    risk_label_map.get(i, f"Class {i}") for i in range(len(proba))
                ],
                "Probability": [float(p) for p in proba],
            }
        )

        st.write("#### Risk Probability Distribution")
        st.dataframe(prob_df, width="stretch")
        st.bar_chart(prob_df.set_index("Risk Class"))
    else:
        st.info("Probability scores are not available for this model.")

    close_card()


# =====================================================
# STEP 4: EXPLAINABILITY
# =====================================================
top_shap_features = None
lime_df = None
counterfactual_df = None

with tab4:
    open_card(
        "Explainable Artificial Intelligence",
        "These outputs help users understand the biomarkers that influenced the prediction.",
    )
    shap_tab, lime_tab, cf_tab = st.tabs(
        ["SHAP Explanation", "LIME Explanation", "Counterfactual Insight"]
    )

    with shap_tab:
        label("STEP 4A: SHAP EXPLANATION")
        try:
            try:
                base_model = model.named_steps["model"]

                if "scaler" in model.named_steps:
                    shap_array = model.named_steps["scaler"].transform(X_input.values)
                    shap_input = pd.DataFrame(shap_array, columns=X_input.columns)
                else:
                    shap_input = X_input

            except Exception:
                base_model = model
                shap_input = X_input

            try:
                explainer = shap.TreeExplainer(base_model)
                shap_values = explainer.shap_values(shap_input)

                if isinstance(shap_values, list):
                    pred_class = int(prediction)
                    values = shap_values[pred_class][0]
                    expected_value = explainer.expected_value[pred_class]

                else:
                    shap_values_array = np.array(shap_values)

                    if len(shap_values_array.shape) == 3:
                        pred_class = int(prediction)
                        values = shap_values_array[0, :, pred_class]
                        expected_value = explainer.expected_value[pred_class]
                    else:
                        values = shap_values_array[0]
                        expected_value = explainer.expected_value

                        if isinstance(expected_value, (list, np.ndarray)):
                            expected_value = expected_value[0]

                explanation = shap.Explanation(
                    values=values,
                    base_values=expected_value,
                    data=X_input.iloc[0].values,
                    feature_names=X_input.columns.tolist(),
                )

            except Exception:
                explainer = shap.Explainer(base_model, shap_input)
                shap_values = explainer(shap_input)

                if len(shap_values.values.shape) == 3:
                    pred_class = int(prediction)
                    explanation = shap.Explanation(
                        values=shap_values.values[0, :, pred_class],
                        base_values=shap_values.base_values[0, pred_class],
                        data=X_input.iloc[0].values,
                        feature_names=X_input.columns.tolist(),
                    )
                else:
                    explanation = shap.Explanation(
                        values=shap_values.values[0],
                        base_values=shap_values.base_values[0],
                        data=X_input.iloc[0].values,
                        feature_names=X_input.columns.tolist(),
                    )

            fig2 = plt.figure(figsize=(10, 6))
            shap.plots.waterfall(explanation, show=False)
            st.pyplot(fig2)

            st.write("#### Top Contributing Biomarkers")

            contrib = pd.Series(explanation.values, index=X_input.columns).sort_values(
                key=np.abs, ascending=False
            )

            top_shap_features = contrib.head(5)

            st.dataframe(
                top_shap_features.reset_index().rename(
                    columns={"index": "Biomarker", 0: "SHAP Contribution"}
                ),
                width="stretch",
            )

        except Exception as e:
            st.warning(f"SHAP explanation could not be generated. Details: {str(e)}")

    with lime_tab:
        label("STEP 4B: LIME EXPLANATION")
        try:
            from lime.lime_tabular import LimeTabularExplainer

            class_names = [
                risk_label_map.get(0, "Low Risk"),
                risk_label_map.get(1, "Medium Risk"),
                risk_label_map.get(2, "High Risk"),
            ]

            lime_explainer = LimeTabularExplainer(
                training_data=np.array([X_input.iloc[0].values]),
                feature_names=X_input.columns.tolist(),
                class_names=class_names,
                mode="classification",
            )

            def lime_predict_fn(data):
                data_df = pd.DataFrame(data, columns=X_input.columns)
                return model.predict_proba(data_df.values)

            lime_exp = lime_explainer.explain_instance(
                data_row=X_input.iloc[0].values,
                predict_fn=lime_predict_fn,
                num_features=min(5, X_input.shape[1]),
            )

            lime_df = pd.DataFrame(
                lime_exp.as_list(),
                columns=["Feature Condition", "Contribution"],
            )

            st.write("#### Local Feature Contributions")
            st.dataframe(lime_df, width="stretch")

        except Exception as e:
            st.warning(f"LIME explanation could not be generated. Details: {str(e)}")

    with cf_tab:
        label("STEP 4C: COUNTERFACTUAL EXPLANATION")
        try:
            counterfactual_results = []
            original_prediction = int(model.predict(X_input.values)[0])

            for feature in X_input.columns:
                original_value = float(X_input.iloc[0][feature])

                for change in [-0.5, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.5]:
                    modified_input = X_input.copy()

                    if original_value == 0:
                        modified_value = change
                    else:
                        modified_value = original_value * (1 + change)

                    modified_input[feature] = modified_value
                    new_prediction = int(model.predict(modified_input.values)[0])

                    if new_prediction != original_prediction:
                        counterfactual_results.append(
                            {
                                "Feature Changed": feature,
                                "Original Value": round(original_value, 4),
                                "Modified Value": round(float(modified_value), 4),
                                "Original Prediction": original_prediction,
                                "New Prediction": new_prediction,
                            }
                        )

            if counterfactual_results:
                st.write("#### Possible Counterfactual Changes")
                counterfactual_df = pd.DataFrame(counterfactual_results)
                st.dataframe(counterfactual_df, width="stretch")
            else:
                counterfactual_df = pd.DataFrame()
                st.info(
                    "No simple counterfactual change was found within the tested range. "
                    "This suggests that the prediction remained stable under the tested feature changes."
                )

        except Exception as e:
            st.warning(
                f"Counterfactual explanation could not be generated. Details: {str(e)}"
            )

    close_card()


# =====================================================
# STEP 5: SUMMARY
# =====================================================
with tab5:
    open_card(
        "Clinical Decision Support Summary",
        "Review the full output before interpreting the model result.",
    )
    label("STEP 5: RESULTS SUMMARY")

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Signal Quality", f"{processed['quality']:.3f}")
    with s2:
        st.metric("Biomarkers Extracted", len(feature_df.columns))
    with s3:
        st.metric("Model Used", "XGBoost")
    with s4:
        st.metric("Interpretability", "SHAP + LIME")

    st.markdown(
        """
        <div class="success-strip">
        Analysis completed successfully. Review the extracted biomarkers, predicted CMD risk level,
        probability distribution, and Explainable AI outputs before making any clinical interpretation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    report_bytes = build_analysis_report(
        channel_name=channel_name,
        signal_length=len(signal),
        processed=processed,
        feature_df=feature_df,
        prediction=prediction,
        readable_prediction=readable_prediction,
        proba=proba,
        risk_label_map=risk_label_map,
        top_shap_features=top_shap_features,
        lime_df=lime_df,
        counterfactual_df=counterfactual_df,
    )

    st.markdown(
        """
        <div class="report-download-card">
            <div class="report-download-title">Download Patient Analysis Report</div>
            <div class="report-download-text">
                Save a copy of the signal summary, extracted biomarkers, predicted risk class,
                probability scores, and explainability outputs for documentation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.download_button(
        label="Download Report",
        data=report_bytes,
        file_name="cmd_insight_ai_analysis_report.txt",
        mime="text/plain",
        help="Download the completed analysis report.",
    )

    st.markdown(
        """
        <div class="footer-note">
        Disclaimer: This system is intended for academic research and clinical decision-support demonstration.
        It does not replace professional medical evaluation, diagnosis, or treatment.
        </div>
        """,
        unsafe_allow_html=True,
    )

    close_card()
