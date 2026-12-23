from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --- Page Config ---
st.set_page_config(
    page_title="Heart Attack Predict",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"
DATA_PATH = BASE_DIR / "Heart Attack Data Set.csv"

FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

# --- Custom Styling ---
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
            position: relative;
            z-index: 1;
        }

        /* --- Subtle ambient floating hearts & stethoscopes --- */
        .ambient-layer {
            position: fixed;
            inset: 0;
            pointer-events: none;
            overflow: hidden;
            z-index: 0;
        }
        .ambient-icon {
            position: absolute;
            bottom: -60px;
            opacity: 0;
            animation: driftUp linear infinite;
            filter: drop-shadow(0 4px 12px rgba(244, 63, 94, 0.25));
            user-select: none;
        }
        @keyframes driftUp {
            0% {
                transform: translateY(0) translateX(0) rotate(0deg) scale(0.8);
                opacity: 0;
            }
            12% { opacity: 0.22; }
            50% {
                transform: translateY(-52vh) translateX(18px) rotate(12deg) scale(1.05);
                opacity: 0.18;
            }
            88% { opacity: 0.12; }
            100% {
                transform: translateY(-112vh) translateX(-14px) rotate(-14deg) scale(0.95);
                opacity: 0;
            }
        }
        .ai-1 { left: 4%;  font-size: 1.6rem; animation-duration: 16s; animation-delay: 0s; }
        .ai-2 { left: 16%; font-size: 1.25rem; animation-duration: 21s; animation-delay: 3s; }
        .ai-3 { left: 29%; font-size: 1.8rem; animation-duration: 19s; animation-delay: 7s; }
        .ai-4 { left: 46%; font-size: 1.35rem; animation-duration: 23s; animation-delay: 1s; }
        .ai-5 { left: 63%; font-size: 1.7rem; animation-duration: 17s; animation-delay: 5s; }
        .ai-6 { left: 78%; font-size: 1.45rem; animation-duration: 20s; animation-delay: 9s; }
        .ai-7 { left: 91%; font-size: 1.85rem; animation-duration: 18s; animation-delay: 2s; }
        .ai-8 { left: 85%; font-size: 1.3rem; animation-duration: 24s; animation-delay: 12s; }

        /* --- Hero Card with live ECG & orbiting stethoscope --- */
        .hero-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #0b1120 0%, #1e1b4b 48%, #4c0519 100%);
            border: 1px solid rgba(251, 113, 133, 0.28);
            border-radius: 22px;
            padding: 1.75rem 2.1rem;
            margin-bottom: 1.45rem;
            color: #f8fafc;
            box-shadow: 0 18px 42px -18px rgba(244, 63, 94, 0.42);
        }
        .hero-content {
            position: relative;
            z-index: 2;
        }
        .hero-top-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .hero-title-wrap {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .beating-heart {
            display: inline-block;
            font-size: 2.35rem;
            line-height: 1;
            filter: drop-shadow(0 0 14px rgba(251, 113, 133, 0.8));
            animation: lubDub 1.35s ease-in-out infinite;
            transform-origin: center;
        }
        @keyframes lubDub {
            0%, 100% { transform: scale(1); }
            14% { transform: scale(1.24); }
            28% { transform: scale(1.04); }
            42% { transform: scale(1.18); }
            62% { transform: scale(1); }
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            margin: 0;
            letter-spacing: -0.025em;
            background: linear-gradient(90deg, #ffffff 0%, #ffe4e6 55%, #fda4af 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .live-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.48);
            color: #a7f3d0;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
        }
        .live-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #34d399;
            box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.8);
            animation: livePulse 1.6s infinite;
        }
        @keyframes livePulse {
            0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.75); }
            70% { box-shadow: 0 0 0 9px rgba(52, 211, 153, 0); }
            100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
        }

        /* Floating stethoscope & hearts inside hero */
        .hero-deco {
            position: absolute;
            pointer-events: none;
            z-index: 1;
            user-select: none;
        }
        .steth-hero {
            right: 118px;
            top: 16px;
            font-size: 2.9rem;
            opacity: 0.9;
            filter: drop-shadow(0 6px 16px rgba(244, 63, 94, 0.45));
            animation: stethSway 4.2s ease-in-out infinite;
            transform-origin: top center;
        }
        @keyframes stethSway {
            0%, 100% { transform: rotate(-10deg) translateY(0); }
            50% { transform: rotate(10deg) translateY(6px); }
        }
        .hero-heart-1 {
            right: 195px;
            top: 18px;
            font-size: 1.3rem;
            opacity: 0.7;
            animation: floatMini 3.2s ease-in-out infinite;
        }
        .hero-heart-2 {
            right: 230px;
            bottom: 42px;
            font-size: 1.15rem;
            opacity: 0.6;
            animation: floatMini 3.8s ease-in-out infinite 0.9s;
        }
        .hero-heart-3 {
            right: 170px;
            bottom: 36px;
            font-size: 1.45rem;
            opacity: 0.65;
            animation: floatMini 3.5s ease-in-out infinite 1.6s;
        }
        @keyframes floatMini {
            0%, 100% { transform: translateY(0) scale(1); }
            50% { transform: translateY(-9px) scale(1.16); }
        }

        /* Live ECG heartbeat wave SVG */
        .ecg-wrap {
            margin-top: 0.85rem;
            width: 100%;
            height: 36px;
            overflow: hidden;
            opacity: 0.92;
        }
        .ecg-line {
            fill: none;
            stroke: url(#ecgGrad);
            stroke-width: 2.6;
            stroke-linecap: round;
            stroke-linejoin: round;
            stroke-dasharray: 1000;
            stroke-dashoffset: 1000;
            animation: ecgTrace 3.2s linear infinite;
            filter: drop-shadow(0 0 6px rgba(251, 113, 133, 0.85));
        }
        @keyframes ecgTrace {
            0% { stroke-dashoffset: 1000; opacity: 0.25; }
            15% { opacity: 1; }
            85% { opacity: 1; }
            100% { stroke-dashoffset: 0; opacity: 0.25; }
        }

        .badge-row {
            margin-top: 0.75rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .badge {
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.18);
            backdrop-filter: blur(6px);
            color: #f1f5f9;
            padding: 0.26rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
        }

        /* Clean section headers */
        .section-heading {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #e11d48;
            font-weight: 700;
            padding: 0.45rem 0 0.35rem 0;
            margin: 0.85rem 0 0.55rem 0;
            border-bottom: 2px solid rgba(244, 63, 94, 0.22);
        }

        /* Result cards */
        .result-card {
            position: relative;
            overflow: hidden;
            border-radius: 20px;
            padding: 1.45rem 1.6rem;
            margin-top: 0.4rem;
            margin-bottom: 1rem;
            transition: transform 0.25s ease, box-shadow 0.25s ease;
        }
        .result-card:hover {
            transform: translateY(-2px);
        }
        .result-high {
            background: linear-gradient(135deg, rgba(220, 38, 38, 0.18), rgba(127, 29, 29, 0.08));
            border: 1px solid rgba(248, 113, 113, 0.6);
            box-shadow: 0 12px 30px -16px rgba(239, 68, 68, 0.55);
        }
        .result-low {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 95, 70, 0.08));
            border: 1px solid rgba(52, 211, 153, 0.6);
            box-shadow: 0 12px 30px -16px rgba(16, 185, 129, 0.5);
        }
        .result-title {
            font-size: 1.38rem;
            font-weight: 800;
            margin: 0 0 0.28rem 0;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .result-desc {
            font-size: 0.94rem;
            opacity: 0.92;
            margin: 0 0 1rem 0;
        }
        .prob-track {
            position: relative;
            width: 100%;
            height: 15px;
            background: rgba(148, 163, 184, 0.22);
            border-radius: 999px;
            overflow: hidden;
            margin: 0.42rem 0 0.35rem 0;
        }
        .prob-fill-high, .prob-fill-low {
            position: relative;
            height: 100%;
            border-radius: 999px;
            overflow: hidden;
            transition: width 0.5s ease;
        }
        .prob-fill-high {
            background: linear-gradient(90deg, #f97316, #ef4444);
        }
        .prob-fill-low {
            background: linear-gradient(90deg, #10b981, #06b6d4);
        }
        .prob-fill-high::after, .prob-fill-low::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.45), transparent);
            animation: barShimmer 2.2s infinite;
        }
        @keyframes barShimmer {
            0% { transform: translateX(-100%); }
            100% { transform: translateX(100%); }
        }
        .metric-mini {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 0.95rem 1rem;
            text-align: center;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .metric-mini:hover {
            transform: translateY(-2px);
            border-color: rgba(244, 63, 94, 0.4);
        }
        .metric-mini .val {
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .metric-mini .lbl {
            font-size: 0.78rem;
            color: #64748b;
            margin-top: 0.22rem;
            font-weight: 500;
        }
        .disclaimer {
            font-size: 0.83rem;
            color: #64748b;
            border-top: 1px solid rgba(148, 163, 184, 0.22);
            padding-top: 0.9rem;
            margin-top: 1.4rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.65rem;
        }
        .footer-credit {
            text-align: right;
            color: #475569;
        }

        /* --- Keep all form row inputs aligned neatly on one line --- */
        div[data-testid="stWidgetLabel"] p {
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            font-size: 0.86rem;
        }
        div[data-testid="stHorizontalBlock"] div[data-testid="stHorizontalBlock"] {
            align-items: flex-end;
        }

        /* --- Responsive: Tablet & Mobile --- */
        @media (max-width: 768px) {
            .main .block-container {
                padding-top: 0.9rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
                padding-bottom: 2rem !important;
            }
            .hero-card {
                padding: 1.2rem 1.15rem;
                border-radius: 16px;
                margin-bottom: 1rem;
            }
            .hero-title {
                font-size: 1.48rem;
            }
            .beating-heart {
                font-size: 1.75rem;
            }
            .live-pill {
                font-size: 0.68rem;
                padding: 0.2rem 0.58rem;
            }
            .steth-hero {
                right: 12px;
                top: 52px;
                font-size: 2rem;
                opacity: 0.45;
            }
            .hero-heart-1, .hero-heart-2, .hero-heart-3 {
                display: none;
            }
            .ecg-wrap {
                margin-top: 0.55rem;
                height: 28px;
            }
            .badge-row {
                gap: 0.35rem;
                margin-top: 0.55rem;
            }
            .badge {
                font-size: 0.72rem;
                padding: 0.2rem 0.58rem;
            }
            .result-card {
                padding: 1.15rem 1.15rem;
                border-radius: 16px;
            }
            .result-title {
                font-size: 1.18rem;
            }
            .metric-mini {
                padding: 0.72rem 0.5rem;
            }
            .metric-mini .val {
                font-size: 1.32rem;
            }
            .disclaimer {
                flex-direction: column;
                align-items: flex-start;
                font-size: 0.8rem;
            }
            .footer-credit {
                text-align: left;
                word-break: break-word;
            }
            .stButton > button {
                min-height: 44px;
            }
            .ambient-icon {
                font-size: 1.1rem !important;
            }
        }

        /* --- Responsive: Very small phones --- */
        @media (max-width: 480px) {
            .hero-title {
                font-size: 1.28rem;
            }
            .beating-heart {
                font-size: 1.5rem;
            }
            .steth-hero {
                font-size: 1.6rem;
                opacity: 0.32;
            }
            .ecg-wrap {
                height: 24px;
            }
        }
    </style>

    <!-- Ambient drifting hearts & stethoscopes -->
    <div class="ambient-layer" aria-hidden="true">
        <span class="ambient-icon ai-1">❤️</span>
        <span class="ambient-icon ai-2">🩺</span>
        <span class="ambient-icon ai-3">💓</span>
        <span class="ambient-icon ai-4">💗</span>
        <span class="ambient-icon ai-5">🩺</span>
        <span class="ambient-icon ai-6">❤️</span>
        <span class="ambient-icon ai-7">💞</span>
        <span class="ambient-icon ai-8">🫀</span>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


# --- Presets ---
PRESETS = {
    "Balanced": {
        "age": 55, "sex": 1, "cp": 1, "trestbps": 130, "chol": 240, "fbs": 0,
        "restecg": 1, "thalach": 153, "exang": 0, "oldpeak": 0.8,
        "slope": 1, "ca": 0, "thal": 2,
    },
    "Low Risk": {
        "age": 41, "sex": 0, "cp": 1, "trestbps": 130, "chol": 204, "fbs": 0,
        "restecg": 0, "thalach": 172, "exang": 0, "oldpeak": 1.4,
        "slope": 2, "ca": 0, "thal": 2,
    },
    "High Risk": {
        "age": 67, "sex": 1, "cp": 0, "trestbps": 160, "chol": 286, "fbs": 0,
        "restecg": 0, "thalach": 108, "exang": 1, "oldpeak": 1.5,
        "slope": 1, "ca": 3, "thal": 2,
    },
}

for key, val in PRESETS["Balanced"].items():
    if f"in_{key}" not in st.session_state:
        st.session_state[f"in_{key}"] = val


def apply_preset(name: str):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = v


# --- Load Artifacts ---
try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

df = load_dataset()

# --- Header ---
st.markdown(
    """
    <div class="hero-card">
        <span class="hero-deco steth-hero" aria-hidden="true">🩺</span>
        <span class="hero-deco hero-heart-1" aria-hidden="true">💗</span>
        <span class="hero-deco hero-heart-2" aria-hidden="true">💓</span>
        <span class="hero-deco hero-heart-3" aria-hidden="true">❤️</span>
        <div class="hero-content">
            <div class="hero-top-row">
                <div class="hero-title-wrap">
                    <span class="beating-heart">❤️</span>
                    <div class="hero-title">Heart Attack Predict</div>
                </div>
                <span class="live-pill"><span class="live-dot"></span>LIVE</span>
            </div>
            <div class="ecg-wrap" aria-hidden="true">
                <svg viewBox="0 0 900 50" width="100%" height="36" preserveAspectRatio="none">
                    <defs>
                        <linearGradient id="ecgGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                            <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.3"/>
                            <stop offset="35%" stop-color="#fb7185"/>
                            <stop offset="70%" stop-color="#f43f5e"/>
                            <stop offset="100%" stop-color="#fda4af" stop-opacity="0.4"/>
                        </linearGradient>
                    </defs>
                    <path class="ecg-line"
                        d="M0,26 L90,26 L108,26 L120,12 L134,40 L148,6 L162,46 L174,26 L210,26
                           L310,26 L326,18 L338,26 L360,26 L372,10 L386,42 L400,4 L414,46 L428,26 L470,26
                           L580,26 L596,26 L610,12 L624,40 L638,6 L652,46 L664,26 L710,26
                           L760,26 L776,16 L790,38 L804,8 L818,44 L832,26 L900,26"/>
                </svg>
            </div>
            <div class="badge-row">
                <span class="badge">Algorithm: Logistic Regression</span>
                <span class="badge">Test Accuracy: 88.52%</span>
                <span class="badge">Features: 13 clinical inputs</span>
                <span class="badge">Dataset: Heart Attack Data Set (303 rows)</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚡ Quick Sample Presets")
    st.caption("Load a real patient profile from the dataset to test the model instantly.")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.button("🟢 Low Risk", width="stretch", on_click=apply_preset, args=("Low Risk",))
    with col_p2:
        st.button("🔴 High Risk", width="stretch", on_click=apply_preset, args=("High Risk",))
    st.button("↺ Reset to Median", width="stretch", on_click=apply_preset, args=("Balanced",))

    st.divider()
    st.markdown("### 📊 Notebook Benchmark")
    st.caption("From `ML/test2.ipynb` (80/20 split, `random_state=42`):")
    st.markdown(
        """
| Model | Accuracy |
| :--- | :---: |
| **Logistic Regression** ⭐ | **88.52%** |
| Random Forest | 83.61% |
| Decision Tree | 75.41% |
| KNN | 68.85% |
        """
    )

    st.divider()
    st.info(
        "**Label mapping note:** In this UCI Cleveland CSV copy, "
        "`target = 0` corresponds to **heart disease / higher risk** and "
        "`target = 1` corresponds to **no heart disease / lower risk** "
        "(confirmed via `oldpeak`, `exang`, `ca`, and `thalach` correlations)."
    )

# --- Tabs ---
tab_pred, tab_insights, tab_data = st.tabs(["🩺 Prediction", "📈 Model Insights", "🗂️ Dataset Preview"])

with tab_pred:
    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        qp1, qp2, qp3 = st.columns(3)
        with qp1:
            st.button("🟢 Low Risk", width="stretch", key="main_low", on_click=apply_preset, args=("Low Risk",))
        with qp2:
            st.button("🔴 High Risk", width="stretch", key="main_high", on_click=apply_preset, args=("High Risk",))
        with qp3:
            st.button("↺ Reset", width="stretch", key="main_reset", on_click=apply_preset, args=("Balanced",))

        st.markdown('<div class="section-heading">🫀 1. Demographics &amp; Vitals</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, step=1, key="in_age", help="Age in years")
        with c2:
            sex = st.selectbox(
                "Sex",
                options=[0, 1],
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)",
                key="in_sex",
            )
        with c3:
            trestbps = st.number_input(
                "Resting BP",
                min_value=80, max_value=220, step=1, key="in_trestbps",
                help="trestbps: Resting blood pressure (mm Hg)",
            )

        c4, c5, c6 = st.columns(3)
        with c4:
            chol = st.number_input(
                "Cholesterol",
                min_value=100, max_value=600, step=1, key="in_chol",
                help="chol: Serum cholesterol (mg/dL)",
            )
        with c5:
            thalach = st.number_input(
                "Max Heart Rate",
                min_value=60, max_value=220, step=1, key="in_thalach",
                help="thalach: Maximum heart rate achieved",
            )
        with c6:
            fbs = st.selectbox(
                "Fasting Sugar",
                options=[0, 1],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                key="in_fbs",
                help="fbs: Fasting blood sugar > 120 mg/dL",
            )

        st.markdown('<div class="section-heading">🩺 2. Symptoms &amp; ECG Indicators</div>', unsafe_allow_html=True)
        c7, c8 = st.columns(2)
        with c7:
            cp_labels = {
                0: "0 — Typical Angina",
                1: "1 — Atypical Angina",
                2: "2 — Non-anginal Pain",
                3: "3 — Asymptomatic",
            }
            cp = st.selectbox(
                "Chest Pain (cp)",
                options=[0, 1, 2, 3],
                format_func=lambda x: cp_labels[x],
                key="in_cp",
            )
        with c8:
            restecg_labels = {
                0: "0 — Normal",
                1: "1 — ST-T Wave Abnormality",
                2: "2 — Left Ventricular Hypertrophy",
            }
            restecg = st.selectbox(
                "Resting ECG",
                options=[0, 1, 2],
                format_func=lambda x: restecg_labels[x],
                key="in_restecg",
                help="restecg: Resting electrocardiographic results",
            )

        c9, c10 = st.columns(2)
        with c9:
            exang = st.selectbox(
                "Exercise Angina",
                options=[0, 1],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                key="in_exang",
                help="exang: Exercise-induced angina",
            )
        with c10:
            oldpeak = st.slider(
                "ST Depression",
                min_value=0.0, max_value=6.2, step=0.1,
                key="in_oldpeak",
                help="oldpeak: ST depression induced by exercise relative to rest",
            )

        st.markdown('<div class="section-heading">💓 3. Angiography &amp; Thalassemia</div>', unsafe_allow_html=True)
        c11, c12, c13 = st.columns(3)
        with c11:
            slope_labels = {
                0: "0 — Upsloping",
                1: "1 — Flat",
                2: "2 — Downsloping",
            }
            slope = st.selectbox(
                "ST Slope",
                options=[0, 1, 2],
                format_func=lambda x: slope_labels[x],
                key="in_slope",
                help="slope: Slope of the peak exercise ST segment",
            )
        with c12:
            ca = st.selectbox(
                "Major Vessels",
                options=[0, 1, 2, 3, 4],
                key="in_ca",
                help="ca: Number of major vessels (0–4) colored by fluoroscopy",
            )
        with c13:
            thal_labels = {
                1: "1 — Fixed Defect",
                2: "2 — Normal",
                3: "3 — Reversible Defect",
            }
            thal = st.selectbox(
                "Thalassemia",
                options=[1, 2, 3],
                format_func=lambda x: thal_labels[x],
                key="in_thal",
                help="thal: Thalassemia test result",
            )

    # --- Live Prediction ---
    input_dict = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }
    input_df = pd.DataFrame([input_dict])[FEATURE_ORDER]

    pred_class = int(model.predict(input_df)[0])
    proba = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    p_class0 = float(proba[classes.index(0)]) * 100.0
    p_class1 = float(proba[classes.index(1)]) * 100.0

    # Dataset-verified mapping: class 0 = higher heart disease risk, class 1 = lower risk
    is_high_risk = pred_class == 0

    # Highlight the matching Low/High Risk button next to Reset
    active_btn_css = (
        """
        .st-key-main_high button {
            background: linear-gradient(135deg, #991b1b, #dc2626) !important;
            border: 2px solid #7f1d1d !important;
            color: #ffffff !important;
            box-shadow: 0 6px 18px -6px rgba(220, 38, 38, 0.7) !important;
            transform: translateY(-1px);
        }
        .st-key-main_high button p {
            color: #ffffff !important;
            font-weight: 700 !important;
        }
        """
        if is_high_risk
        else """
        .st-key-main_low button {
            background: linear-gradient(135deg, #065f46, #059669) !important;
            border: 2px solid #064e3b !important;
            color: #ffffff !important;
            box-shadow: 0 6px 18px -6px rgba(5, 150, 105, 0.7) !important;
            transform: translateY(-1px);
        }
        .st-key-main_low button p {
            color: #ffffff !important;
            font-weight: 700 !important;
        }
        """
    )
    st.markdown(f"<style>{active_btn_css}</style>", unsafe_allow_html=True)

    with right_col:
        st.markdown("### 🩺 Live Prediction")
        st.caption("Updates automatically as you adjust any clinical value.")

        if is_high_risk:
            st.markdown(
                f"""
                <div class="result-card result-high">
                    <div class="result-title"><span class="beating-heart" style="font-size:1.55rem;">💓</span> Higher Heart Attack Risk</div>
                    <p class="result-desc">
                        Model predicts <strong>Class 0</strong> (heart attack risk pattern in this dataset).
                        Consider consulting a healthcare professional for clinical evaluation.
                    </p>
                    <div style="display:flex; justify-content:space-between; font-size:0.86rem; font-weight:600;">
                        <span>Estimated Risk Probability (Class 0)</span>
                        <span>{p_class0:.1f}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill-high" style="width:{min(max(p_class0, 2), 100):.1f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card result-low">
                    <div class="result-title"><span class="beating-heart" style="font-size:1.55rem; animation-duration:1.8s;">💚</span> Lower Heart Attack Risk</div>
                    <p class="result-desc">
                        Model predicts <strong>Class 1</strong> (lower heart attack risk pattern in this dataset).
                        Maintain healthy habits and regular check-ups.
                    </p>
                    <div style="display:flex; justify-content:space-between; font-size:0.86rem; font-weight:600;">
                        <span>Healthy / Low-Risk Probability (Class 1)</span>
                        <span>{p_class1:.1f}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill-low" style="width:{min(max(p_class1, 2), 100):.1f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                f"""
                <div class="metric-mini">
                    <div class="val" style="color:#f87171;">{p_class0:.1f}%</div>
                    <div class="lbl">Class 0 (Higher Risk)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="metric-mini">
                    <div class="val" style="color:#34d399;">{p_class1:.1f}%</div>
                    <div class="lbl">Class 1 (Lower Risk)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        with st.expander("View exact input row sent to model"):
            st.dataframe(input_df, width="stretch", hide_index=True)

with tab_insights:
    st.subheader("Model Comparison (`ML/test2.ipynb`)")
    bench_df = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "Decision Tree", "KNN"],
            "Accuracy (%)": [88.52, 83.61, 75.41, 68.85],
        }
    ).set_index("Model")
    st.bar_chart(bench_df, height=260)

    if hasattr(model, "coef_"):
        st.subheader("Logistic Regression Feature Coefficients")
        st.caption(
            "Positive values push prediction toward **Class 1 (Lower Risk)**; "
            "negative values push toward **Class 0 (Higher Risk)**."
        )
        coef_df = pd.DataFrame(
            {
                "Feature": FEATURE_ORDER,
                "Coefficient": np.round(model.coef_[0], 4),
            }
        ).sort_values("Coefficient")
        st.bar_chart(coef_df.set_index("Feature"), height=340)

with tab_data:
    st.subheader("Training Dataset (`Heart Attack Data Set.csv`)")
    if df is not None:
        d1, d2, d3 = st.columns(3)
        d1.metric("Total Rows", df.shape[0])
        d2.metric("Features", df.shape[1] - 1)
        d3.metric("Class 1 / Class 0", f"{int((df['target']==1).sum())} / {int((df['target']==0).sum())}")
        st.dataframe(df, width="stretch", height=380)
    else:
        st.warning("`Heart Attack Data Set.csv` was not found in the `ML` folder.")

st.markdown(
    """
    <div class="disclaimer">
        <span><strong>Note:</strong> Predictions are statistical estimates based on dataset patterns (88.52% test accuracy) and should be interpreted alongside professional medical advice.</span>
        <span class="footer-credit">
            <strong>Developed by Arpit Patidar</strong> &middot; For more information:
            <a href="mailto:arpitptdr250@gmail.com" style="color:#e11d48; text-decoration:none; font-weight:600;">arpitptdr250@gmail.com</a>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
