"""
Disease Prediction System — Streamlit Dashboard
================================================

A professional, dark-themed Streamlit application for predicting disease
risk using trained ML models.  Supports Diabetes and Heart Disease with
interactive input forms, real-time prediction, SHAP explanations, and
rich reports.

Run
---
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so `src.*` imports work when launched
# from any working directory.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.predict import get_shap_explanation, load_model, predict  # noqa: E402
from src.utils import get_disease_config  # noqa: E402

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
MODELS_DIR = _PROJECT_ROOT / "models"
IMAGES_DIR = _PROJECT_ROOT / "images"
REPORTS_DIR = _PROJECT_ROOT / "reports"

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                          PAGE CONFIG                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                          CUSTOM CSS                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

CUSTOM_CSS = """
<style>
/* ── Google Font ─────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root variables ──────────────────────────────────────────────────── */
:root {
    --bg-primary:   #0a0a2e;
    --bg-secondary: #1a1a4e;
    --accent-cyan:  #00d4ff;
    --accent-purple:#7b2ff7;
    --success:      #00e676;
    --danger:       #ff1744;
    --text-primary: #e8e8f0;
    --text-muted:   #9e9eb8;
    --card-bg:      rgba(26, 26, 78, 0.55);
    --glass-border: rgba(255, 255, 255, 0.08);
}

/* ── Global ──────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background: linear-gradient(135deg, var(--bg-primary) 0%, #0d0d3b 40%, var(--bg-secondary) 100%);
}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d3d 0%, #141452 50%, #0d0d3d 100%) !important;
    border-right: 1px solid var(--glass-border);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--accent-cyan) !important;
}

/* ── Glass card ──────────────────────────────────────────────────────── */
.glass-card {
    background: var(--card-bg);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 20px;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0, 212, 255, 0.10);
}

/* ── Metric card ─────────────────────────────────────────────────────── */
.metric-card {
    background: var(--card-bg);
    backdrop-filter: blur(14px);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s ease;
}
.metric-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent-cyan), var(--accent-purple));
}
.metric-card:hover {
    transform: translateY(-4px);
}
.metric-value {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--accent-cyan), var(--accent-purple));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 8px 0 4px;
}
.metric-label {
    font-size: 0.92rem;
    color: var(--text-muted);
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ── Hero ────────────────────────────────────────────────────────────── */
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--accent-cyan) 0%, var(--accent-purple) 50%, var(--accent-cyan) 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradient-shift 4s ease infinite;
    margin-bottom: 4px;
}
@keyframes gradient-shift {
    0%   { background-position: 0% center; }
    50%  { background-position: 100% center; }
    100% { background-position: 0% center; }
}
.hero-sub {
    font-size: 1.15rem;
    color: var(--text-muted);
    margin-top: 0;
}

/* ── Result badge ────────────────────────────────────────────────────── */
.result-positive {
    background: linear-gradient(135deg, rgba(255,23,68,0.15), rgba(255,23,68,0.05));
    border: 1px solid rgba(255,23,68,0.3);
    border-radius: 14px;
    padding: 28px;
    text-align: center;
}
.result-negative {
    background: linear-gradient(135deg, rgba(0,230,118,0.15), rgba(0,230,118,0.05));
    border: 1px solid rgba(0,230,118,0.3);
    border-radius: 14px;
    padding: 28px;
    text-align: center;
}
.result-label {
    font-size: 2rem;
    font-weight: 700;
}
.risk-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.95rem;
    margin-top: 8px;
}
.risk-low    { background: rgba(0,230,118,0.2); color: #00e676; border: 1px solid rgba(0,230,118,0.4); }
.risk-medium { background: rgba(255,193,7,0.2);  color: #ffc107; border: 1px solid rgba(255,193,7,0.4); }
.risk-high   { background: rgba(255,23,68,0.2);  color: #ff1744; border: 1px solid rgba(255,23,68,0.4); }

/* ── Progress / gauge ────────────────────────────────────────────────── */
.prob-bar-bg {
    background: rgba(255,255,255,0.06);
    border-radius: 10px;
    height: 22px;
    width: 100%;
    overflow: hidden;
    margin: 12px 0;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 10px;
    transition: width 0.8s ease;
}

/* ── Tech badge ──────────────────────────────────────────────────────── */
.tech-badge {
    display: inline-block;
    background: rgba(123,47,247,0.15);
    border: 1px solid rgba(123,47,247,0.3);
    color: #b388ff;
    padding: 5px 14px;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 500;
    margin: 4px 3px;
}

/* ── Streamlit overrides ─────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-cyan), var(--accent-purple)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 40px !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    letter-spacing: 0.5px;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(0,212,255,0.25) !important;
}

div[data-testid="stExpander"] {
    background: var(--card-bg) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
}

.stDataFrame { border-radius: 12px; overflow: hidden; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                          HELPER FUNCTIONS                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝


def _models_exist(disease_key: str) -> bool:
    """Return ``True`` when both model and scaler files exist for *disease_key*."""
    return (
        (MODELS_DIR / f"{disease_key}_best_model.joblib").exists()
        and (MODELS_DIR / f"{disease_key}_scaler.joblib").exists()
    )


def _glass(html: str) -> None:
    """Render *html* inside a glass-card wrapper."""
    st.markdown(f'<div class="glass-card">{html}</div>', unsafe_allow_html=True)


def _metric_card(value: str, label: str) -> str:
    """Return the HTML for a single metric card."""
    return (
        f'<div class="metric-card">'
        f'  <div class="metric-value">{value}</div>'
        f'  <div class="metric-label">{label}</div>'
        f'</div>'
    )


def _risk_css_class(category: str) -> str:
    return {
        "Low Risk": "risk-low",
        "Medium Risk": "risk-medium",
        "High Risk": "risk-high",
    }.get(category, "risk-medium")


def _prob_color(prob: float) -> str:
    if prob < 0.3:
        return "linear-gradient(90deg, #00e676, #69f0ae)"
    elif prob < 0.7:
        return "linear-gradient(90deg, #ffc107, #ffab00)"
    else:
        return "linear-gradient(90deg, #ff1744, #ff5252)"


def _load_performance_summary() -> Optional[pd.DataFrame]:
    """Try to load a model performance CSV from reports/."""
    for name in ("model_performance_summary.csv", "performance_summary.csv", "results.csv"):
        path = REPORTS_DIR / name
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception:
                continue
    return None


def _collect_images(keyword: str = "") -> List[Path]:
    """Collect image files from ``images/`` whose name contains *keyword*."""
    if not IMAGES_DIR.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".svg", ".webp"}
    imgs = sorted(
        p for p in IMAGES_DIR.iterdir()
        if p.suffix.lower() in exts and keyword.lower() in p.stem.lower()
    )
    return imgs


def _collect_reports() -> List[Path]:
    """Collect markdown reports from ``reports/``."""
    if not REPORTS_DIR.exists():
        return []
    return sorted(REPORTS_DIR.glob("*.md"))


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                             SIDEBAR                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

with st.sidebar:
    st.markdown(
        '<h1 style="text-align:center;">🏥 DPS</h1>'
        '<p style="text-align:center;color:#9e9eb8;font-size:0.85rem;">'
        "Disease Prediction System</p>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Home", "🩺 Disease Prediction", "📊 Reports & Analysis"],
        index=0,
    )

    st.markdown("---")

    disease_display = st.selectbox(
        "Select Disease",
        ["Diabetes", "Heart Disease"],
        index=0,
    )
    disease_key = "diabetes" if disease_display == "Diabetes" else "heart"

    st.markdown("---")

    st.markdown(
        '<div style="text-align:center;color:#555;font-size:0.75rem;padding-top:20px;">'
        "Built with ❤️ using Streamlit<br>"
        "© 2026 Disease Prediction System"
        "</div>",
        unsafe_allow_html=True,
    )

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                              HOME PAGE                                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

if page == "🏠 Home":
    # ── Hero ──────────────────────────────────────────────────────────────
    st.markdown(
        '<div style="text-align:center;padding:30px 0 10px;">'
        '  <div class="hero-title">Disease Prediction System</div>'
        '  <p class="hero-sub">Advanced Machine Learning for Early Health Risk Assessment</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Key metrics ───────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(_metric_card("4+", "Models Trained"), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_card("2", "Diseases Covered"), unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_card("85-95%", "Accuracy Range"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Project overview ──────────────────────────────────────────────────
    _glass(
        "<h3 style='color:#00d4ff;margin-top:0;'>📋 Project Overview</h3>"
        "<p style='color:#c8c8e0;line-height:1.7;'>"
        "This system uses supervised machine learning classifiers — including "
        "<b>Logistic Regression</b>, <b>Random Forest</b>, <b>Support Vector Machine</b>, "
        "and <b>K-Nearest Neighbors</b> — to predict the likelihood of common diseases "
        "from patient diagnostic measurements.  Models are trained on well-known public "
        "health datasets, evaluated with cross-validation, and the best performer is "
        "automatically selected for deployment.</p>"
    )

    # ── Dataset cards ─────────────────────────────────────────────────────
    d1, d2 = st.columns(2)
    with d1:
        _glass(
            "<h4 style='color:#00d4ff;margin-top:0;'>🩸 Diabetes Dataset</h4>"
            "<ul style='color:#c8c8e0;line-height:1.8;'>"
            "<li><b>Source:</b> Pima Indians Diabetes (NIDDK)</li>"
            "<li><b>Samples:</b> 768</li>"
            "<li><b>Features:</b> 8 diagnostic measurements</li>"
            "<li><b>Target:</b> Diabetes onset within 5 years</li>"
            "</ul>"
        )
    with d2:
        _glass(
            "<h4 style='color:#00d4ff;margin-top:0;'>❤️ Heart Disease Dataset</h4>"
            "<ul style='color:#c8c8e0;line-height:1.8;'>"
            "<li><b>Source:</b> Cleveland Heart Disease (UCI)</li>"
            "<li><b>Samples:</b> 303</li>"
            "<li><b>Features:</b> 13 clinical attributes</li>"
            "<li><b>Target:</b> Presence of heart disease</li>"
            "</ul>"
        )

    # ── Performance table ─────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    _glass("<h3 style='color:#00d4ff;margin-top:0;'>📊 Model Performance Summary</h3>")

    perf_df = _load_performance_summary()
    if perf_df is not None:
        st.dataframe(perf_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "No performance report found yet.  Train the models first to generate "
            "evaluation metrics (expected at `reports/model_performance_summary.csv`)."
        )

    # ── Tech stack ────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    techs = [
        "Python", "Scikit-learn", "Streamlit", "Pandas", "NumPy",
        "Matplotlib", "Seaborn", "SHAP", "Joblib",
    ]
    badges_html = " ".join(f'<span class="tech-badge">{t}</span>' for t in techs)
    _glass(
        "<h3 style='color:#00d4ff;margin-top:0;'>🛠️ Tech Stack</h3>"
        f"<div style='margin-top:12px;'>{badges_html}</div>"
    )


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                        DISEASE PREDICTION PAGE                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

elif page == "🩺 Disease Prediction":
    st.markdown(
        f'<div class="hero-title" style="font-size:2.2rem;text-align:center;">'
        f"🩺 {disease_display} Prediction</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Check model availability ──────────────────────────────────────────
    if not _models_exist(disease_key):
        st.warning(
            f"⚠️  Trained models for **{disease_display}** were not found in `models/`.  "
            "Please run the training pipeline first to generate "
            f"`{disease_key}_best_model.joblib` and `{disease_key}_scaler.joblib`.",
            icon="⚠️",
        )

    # ── Input form ────────────────────────────────────────────────────────
    _glass(f"<h3 style='color:#00d4ff;margin-top:0;'>📝 Enter Patient Details — {disease_display}</h3>")

    input_data: Dict[str, Any] = {}

    if disease_key == "diabetes":
        col_a, col_b = st.columns(2)
        with col_a:
            input_data["Pregnancies"] = st.number_input(
                "Pregnancies", min_value=0, max_value=20, value=1, step=1,
                help="Number of times pregnant",
            )
            input_data["Glucose"] = st.number_input(
                "Glucose (mg/dL)", min_value=0, max_value=250, value=120, step=1,
                help="Plasma glucose concentration",
            )
            input_data["BloodPressure"] = st.number_input(
                "Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70, step=1,
                help="Diastolic blood pressure",
            )
            input_data["SkinThickness"] = st.number_input(
                "Skin Thickness (mm)", min_value=0, max_value=100, value=20, step=1,
                help="Triceps skin fold thickness",
            )
        with col_b:
            input_data["Insulin"] = st.number_input(
                "Insulin (mu U/mL)", min_value=0, max_value=900, value=80, step=1,
                help="2-hour serum insulin",
            )
            input_data["BMI"] = st.number_input(
                "BMI (kg/m²)", min_value=0.0, max_value=70.0, value=25.0, step=0.1,
                help="Body mass index",
            )
            input_data["DiabetesPedigreeFunction"] = st.number_input(
                "Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.47, step=0.01,
                help="Genetic predisposition score",
            )
            input_data["Age"] = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=30, step=1,
                help="Patient age",
            )

    else:  # heart disease
        col_a, col_b = st.columns(2)
        with col_a:
            input_data["age"] = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=55, step=1,
            )
            sex_display = st.selectbox("Sex", ["Male", "Female"])
            input_data["sex"] = 1 if sex_display == "Male" else 0

            cp_map = {
                "Typical Angina": 0,
                "Atypical Angina": 1,
                "Non-anginal Pain": 2,
                "Asymptomatic": 3,
            }
            input_data["cp"] = cp_map[st.selectbox("Chest Pain Type", list(cp_map.keys()))]

            input_data["trestbps"] = st.number_input(
                "Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=130, step=1,
            )
            input_data["chol"] = st.number_input(
                "Cholesterol (mg/dL)", min_value=100, max_value=600, value=250, step=1,
            )
            fbs_display = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No", "Yes"])
            input_data["fbs"] = 1 if fbs_display == "Yes" else 0

            restecg_map = {"Normal": 0, "ST-T abnormality": 1, "LV hypertrophy": 2}
            input_data["restecg"] = restecg_map[
                st.selectbox("Resting ECG", list(restecg_map.keys()))
            ]

        with col_b:
            input_data["thalach"] = st.number_input(
                "Max Heart Rate Achieved", min_value=60, max_value=220, value=150, step=1,
            )
            exang_display = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
            input_data["exang"] = 1 if exang_display == "Yes" else 0

            input_data["oldpeak"] = st.number_input(
                "ST Depression (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1,
            )

            slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
            input_data["slope"] = slope_map[
                st.selectbox("Slope of Peak Exercise ST", list(slope_map.keys()))
            ]

            input_data["ca"] = st.number_input(
                "Number of Major Vessels (0-4)", min_value=0, max_value=4, value=0, step=1,
            )

            thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}
            input_data["thal"] = thal_map[
                st.selectbox("Thalassemia", list(thal_map.keys()))
            ]

    # ── Predict button ────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        predict_clicked = st.button("🔬  Run Prediction", use_container_width=True)

    # ── Results ───────────────────────────────────────────────────────────
    if predict_clicked:
        if not _models_exist(disease_key):
            st.error(
                f"Cannot predict — trained model files for **{disease_display}** are missing.  "
                "Please train the model first.",
                icon="🚫",
            )
        else:
            with st.spinner("Analyzing patient data…"):
                try:
                    result = predict(disease_key, input_data)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}", icon="❌")
                    st.stop()

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Result card ───────────────────────────────────────────────
            pred_label = result["prediction_label"]
            probability = result["probability"]
            risk_cat = result["risk_category"]
            risk_cls = _risk_css_class(risk_cat)
            card_cls = "result-positive" if result["prediction"] == 1 else "result-negative"
            emoji = "⚠️" if result["prediction"] == 1 else "✅"
            label_color = "#ff1744" if result["prediction"] == 1 else "#00e676"

            st.markdown(
                f'<div class="{card_cls}">'
                f'  <div class="result-label" style="color:{label_color};">{emoji} {pred_label}</div>'
                f'  <p style="color:#c8c8e0;margin:8px 0 4px;">Probability of disease: '
                f'<b>{probability:.1%}</b></p>'
                f'  <span class="risk-badge {risk_cls}">{risk_cat}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

            # ── Probability gauge ─────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            pct = int(probability * 100)
            fill_color = _prob_color(probability)
            st.markdown(
                f'<div class="glass-card">'
                f'  <h4 style="color:#00d4ff;margin-top:0;">📈 Probability Gauge</h4>'
                f'  <div class="prob-bar-bg">'
                f'    <div class="prob-bar-fill" style="width:{pct}%;background:{fill_color};"></div>'
                f"  </div>"
                f'  <p style="color:#c8c8e0;text-align:center;">{probability:.2%} confidence</p>'
                f"</div>",
                unsafe_allow_html=True,
            )

            # ── SHAP Explanation ──────────────────────────────────────────
            with st.expander("🔍 Feature Importance (SHAP Explanation)", expanded=False):
                try:
                    shap_values, expected_value, feature_names = get_shap_explanation(
                        disease_key, input_data,
                    )
                    sv = shap_values[0] if shap_values.ndim == 2 else shap_values

                    shap_df = pd.DataFrame({
                        "Feature": feature_names,
                        "SHAP Value": sv,
                        "Abs Impact": np.abs(sv),
                    }).sort_values("Abs Impact", ascending=False)

                    st.markdown(
                        '<p style="color:#c8c8e0;">Features ordered by impact on this '
                        "prediction (positive SHAP → pushes toward disease, "
                        "negative → pushes away):</p>",
                        unsafe_allow_html=True,
                    )

                    # Horizontal bar chart
                    import matplotlib.pyplot as plt  # noqa: E402

                    fig, ax = plt.subplots(figsize=(8, max(3, len(feature_names) * 0.4)))
                    fig.patch.set_facecolor("#0a0a2e")
                    ax.set_facecolor("#0a0a2e")
                    colors = ["#ff1744" if v > 0 else "#00d4ff" for v in shap_df["SHAP Value"]]
                    ax.barh(shap_df["Feature"], shap_df["SHAP Value"], color=colors)
                    ax.set_xlabel("SHAP Value", color="#c8c8e0")
                    ax.tick_params(colors="#c8c8e0")
                    for spine in ax.spines.values():
                        spine.set_color("#333")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                except Exception as exc:
                    st.info(
                        f"SHAP explanation is unavailable for this model: {exc}",
                        icon="ℹ️",
                    )

            # ── Risk factors panel ────────────────────────────────────────
            with st.expander("📋 Risk Factors & Input Summary", expanded=False):
                config = get_disease_config(disease_key)
                feat_desc = config.get("feature_descriptions", {})
                rows = []
                for feat in config["features"]:
                    rows.append({
                        "Feature": feat,
                        "Value": input_data.get(feat, "—"),
                        "Description": feat_desc.get(feat, ""),
                    })
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                        REPORTS & ANALYSIS PAGE                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

elif page == "📊 Reports & Analysis":
    st.markdown(
        '<div class="hero-title" style="font-size:2.2rem;text-align:center;">'
        "📊 Reports &amp; Analysis</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Images / Charts ───────────────────────────────────────────────────
    chart_sections = {
        "Correlation Heatmaps": "correlation",
        "Class Distribution": "distribution",
        "Model Comparison": "comparison",
        "ROC Curves": "roc",
        "Feature Importance": "importance",
    }

    found_any_image = False
    for section_title, keyword in chart_sections.items():
        imgs = _collect_images(keyword)
        if imgs:
            found_any_image = True
            _glass(f"<h3 style='color:#00d4ff;margin-top:0;'>📈 {section_title}</h3>")
            cols = st.columns(min(len(imgs), 3))
            for idx, img_path in enumerate(imgs):
                with cols[idx % len(cols)]:
                    st.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), use_container_width=True)

    # Show remaining images not matched by keywords
    matched_stems = set()
    for kw in chart_sections.values():
        matched_stems.update(p.stem for p in _collect_images(kw))

    other_imgs = [p for p in _collect_images() if p.stem not in matched_stems]
    if other_imgs:
        found_any_image = True
        _glass("<h3 style='color:#00d4ff;margin-top:0;'>📷 Other Visualisations</h3>")
        cols = st.columns(min(len(other_imgs), 3))
        for idx, img_path in enumerate(other_imgs):
            with cols[idx % len(cols)]:
                st.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), use_container_width=True)

    if not found_any_image:
        st.info(
            "No charts found in `images/`.  Train the models and generate visualisations first.",
            icon="📈",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Markdown reports ──────────────────────────────────────────────────
    reports = _collect_reports()
    if reports:
        _glass("<h3 style='color:#00d4ff;margin-top:0;'>📝 Markdown Reports</h3>")
        for rpt in reports:
            with st.expander(f"📄 {rpt.stem.replace('_', ' ').title()}", expanded=False):
                st.markdown(rpt.read_text(encoding="utf-8"), unsafe_allow_html=True)
    else:
        st.info(
            "No markdown reports found in `reports/`.  They will appear here after training.",
            icon="📝",
        )
