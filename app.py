"""Clinical Patient Diagnostic Risk Assessor - Streamlit application.

A polished, professional healthcare analytics dashboard built on Streamlit.
It is an EDUCATIONAL machine learning prototype and explicitly not a medical
diagnostic system. All numbers shown come from the actual dataset and from
the models trained by ``python src/train_model.py``.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_preprocessing import (
    BASE_DIR,
    DATA_DIR,
    FEATURES,
    FIGURES_DIR,
    GENDER_ORDER,
    MODELS_DIR,
    REPORTS_DIR,
    SMOKING_ORDER,
    TARGET_COLUMN,
    describe_dataset,
    get_dataset_path,
    load_dataset,
)
from src.eda import (
    ACCENT,
    ACCENT_DARK,
    GOLD,
    GRAY,
    MUTED,
    NAVY,
    RED,
    plot_categorical_distribution,
    plot_correlation_heatmap,
    plot_numeric_distribution,
    plot_target_distribution,
    setup_plot_style,
)
from src.evaluate_model import SELECTION_WEIGHTS
from src.predict import load_model_artifact, predict_single

st.set_page_config(
    page_title="Clinical Patient Diagnostic Risk Assessor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design system (offline, no external assets)
# ---------------------------------------------------------------------------
CSS = """
:root{
  --accent:#0E8388; --accent-dark:#0B6B6F; --accent-soft:#E4F3F4;
  --navy:#0E2A38; --bg:#F3F7F8; --card:#FFFFFF; --text:#1B2A32; --muted:#5E7078;
  --border:#E2EAED; --red:#C14953; --gold:#E3A857;
  --shadow:0 1px 3px rgba(14,42,56,.06),0 6px 18px rgba(14,42,56,.07);
}
html, body, [class*="css"], [data-testid="stAppViewContainer"]{
  font-family:"Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
  color:var(--text);
}
.stApp{ background:var(--bg); }
[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:2rem; padding-bottom:3rem; max-width:1200px; margin:0 auto; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg, #0E2A38 0%, #123A4D 100%);
}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] div{ color:#DCE9ED; }
section[data-testid="stSidebar"] hr{ border-color:rgba(255,255,255,.12); }
.sidebar-brand{ display:flex; align-items:center; gap:.7rem; padding:.4rem .2rem .8rem; }
.sidebar-logo{ font-size:2rem; line-height:1; }
.sidebar-title{ font-size:1.05rem; font-weight:700; color:#fff; letter-spacing:.01em; }
.sidebar-sub{ font-size:.76rem; color:#9FBCC7; letter-spacing:.05em; }
.sidebar-foot{ margin-top:1.4rem; padding:.4rem .2rem 0; border-top:1px solid rgba(255,255,255,.12); }
.edu-badge{ display:inline-block; background:rgba(227,168,87,.18); color:#F3C67E;
  border:1px solid rgba(227,168,87,.35); border-radius:999px; padding:.25rem .7rem;
  font-size:.72rem; font-weight:600; letter-spacing:.05em; }
.sidebar-disclaimer{ font-size:.72rem; color:#9FBCC7; line-height:1.45; margin-top:.5rem; }
[data-testid="stSidebar"] [role="radiogroup"] label{
  padding:.5rem .7rem; border-radius:10px; margin-bottom:.15rem; transition:background .12s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{ background:rgba(255,255,255,.08); }
[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"]{
  background:var(--accent); color:#fff !important; font-weight:600;
}
[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] > div:first-child{ border-color:#fff; }

/* ---------- Headers / hero ---------- */
.hero{
  background:linear-gradient(135deg, #0E2A38 0%, #15596A 100%);
  color:#fff; border-radius:18px; padding:2.1rem 2.3rem;
  box-shadow:var(--shadow); margin-bottom:.4rem;
}
.hero .tag{ display:inline-block; background:rgba(255,255,255,.13);
  border:1px solid rgba(255,255,255,.25); padding:.25rem .75rem; border-radius:999px;
  font-size:.74rem; letter-spacing:.06em; text-transform:uppercase; }
.hero h1{ color:#fff; margin:.7rem 0 .2rem; font-size:2.05rem; line-height:1.12; letter-spacing:-.01em; }
.hero-sub{ font-size:1.05rem; color:#BFE3E8; font-weight:600; }
.hero-desc{ font-size:.94rem; color:#D7E7EC; max-width:640px; line-height:1.6; }
.page-head{ display:flex; align-items:center; gap:.9rem; margin:.2rem 0 1.1rem; }
.page-icon{ font-size:2.1rem; }
.page-title{ font-size:1.7rem; font-weight:800; color:var(--navy); letter-spacing:-.01em; line-height:1.1; }
.page-sub{ color:var(--muted); font-size:.95rem; margin-top:.1rem; }

/* ---------- Cards ---------- */
.metric-card{
  background:var(--card); border:1px solid var(--border); border-radius:14px;
  padding:1.05rem 1.15rem; box-shadow:var(--shadow); height:100%;
}
.metric-card .label{ font-size:.74rem; color:var(--muted); text-transform:uppercase;
  letter-spacing:.06em; font-weight:600; }
.metric-card .value{ font-size:1.55rem; font-weight:800; color:var(--navy); line-height:1.2; margin-top:.2rem; word-break:break-word; }
.metric-card .sub{ font-size:.76rem; color:var(--muted); margin-top:.25rem; }
.metric-card .icon{ font-size:1.35rem; margin-bottom:.35rem; }
.card{ background:var(--card); border:1px solid var(--border); border-radius:14px;
  padding:1.35rem 1.45rem; box-shadow:var(--shadow); margin-bottom:1rem; }
.card h4{ margin:0 0 .4rem; color:var(--navy); }
.card-title{ font-size:1.05rem; font-weight:700; color:var(--navy); margin-bottom:.15rem; }
.card-sub{ font-size:.85rem; color:var(--muted); margin-bottom:1rem; }

/* ---------- Result ---------- */
.result-card{ border-radius:16px; padding:1.7rem 1.8rem; color:#fff;
  box-shadow:var(--shadow); text-align:center; margin-bottom:1.1rem; }
.result-pos{ background:linear-gradient(135deg, #C14953 0%, #8E2E38 100%); }
.result-neg{ background:linear-gradient(135deg, #0E8388 0%, #0B6B6F 100%); }
.result-card .result-label{ font-size:.76rem; text-transform:uppercase; letter-spacing:.12em; opacity:.9; }
.result-card .big{ font-size:2.3rem; font-weight:800; letter-spacing:.02em; margin:.25rem 0 .1rem; }
.result-card .sub{ opacity:.92; font-size:.95rem; }
.chip{ display:inline-block; background:var(--accent-soft); color:var(--accent-dark);
  border-radius:999px; padding:.32rem .85rem; font-size:.85rem; font-weight:600; margin:.18rem .22rem .18rem 0; }
.prob-row{ display:flex; justify-content:space-between; font-size:.85rem; margin-top:.55rem; }
.prob-bar{ height:8px; background:#E7EDF1; border-radius:999px; overflow:hidden; margin-top:.2rem; }
.prob-fill{ height:100%; background:var(--accent); border-radius:999px; }
.prob-fill.red{ background:var(--red); }

/* ---------- Workflow ---------- */
.flow-step{ background:var(--card); border:1px solid var(--border); border-radius:14px;
  padding:1.05rem .6rem; text-align:center; box-shadow:var(--shadow); height:100%; }
.flow-step .n{ font-size:1.5rem; }
.flow-step .t{ font-size:.88rem; font-weight:700; color:var(--navy); margin-top:.3rem; }
.flow-arrow{ display:flex; align-items:center; justify-content:center;
  color:var(--accent); font-size:1.25rem; font-weight:700; }

/* ---------- Tables ---------- */
table.comp{ width:100%; border-collapse:collapse; background:#fff; border-radius:12px; overflow:hidden;
  box-shadow:var(--shadow); border:1px solid var(--border); }
table.comp th{ background:var(--navy); color:#fff; padding:.65rem .85rem; font-size:.8rem; text-align:left; letter-spacing:.03em; }
table.comp td{ padding:.6rem .85rem; border-bottom:1px solid var(--border); font-size:.88rem; color:var(--text); }
table.comp tr:last-child td{ border-bottom:none; }
table.comp tr.best td{ background:var(--accent-soft); font-weight:700; color:var(--accent-dark); }

/* ---------- Buttons / widgets ---------- */
.stButton>button, [data-testid="stFormSubmitButton"] button{
  background:var(--accent); color:#fff; border:1px solid var(--accent);
  border-radius:10px; padding:.55rem 1.1rem; font-weight:600;
  box-shadow:var(--shadow); transition:all .15s ease;
}
.stButton>button:hover, [data-testid="stFormSubmitButton"] button:hover{
  background:var(--accent-dark); border-color:var(--accent-dark); color:#fff; }
[data-testid="stFormSubmitButton"] button{ width:100%; font-size:1.02rem; padding:.8rem 1rem; }
[data-testid="stNumberInput"] input, [data-testid="stSelectbox"]>div>div{
  border-radius:9px !important; border:1px solid var(--border) !important; background:#fff !important;
}
[data-testid="stNumberInput"] input:focus, [data-testid="stSelectbox"]>div>div:focus{
  border-color:var(--accent) !important; box-shadow:0 0 0 1px var(--accent) !important; }
[data-testid="stRadio"] label{ font-size:.92rem; }

/* ---------- Form sections ---------- */
.form-card{ background:var(--card); border:1px solid var(--border); border-radius:16px;
  padding:1.6rem 1.7rem; box-shadow:var(--shadow); }
.form-section-title{ font-size:.92rem; font-weight:700; color:var(--accent-dark);
  text-transform:uppercase; letter-spacing:.08em; margin:1.2rem 0 .7rem; }
.form-section-title:first-of-type{ margin-top:0; }
.form-section-title::after{ content:""; display:block; height:1px; background:var(--border); margin-top:.5rem; }
.field-help{ font-size:.75rem; color:var(--muted); margin-top:-.4rem; margin-bottom:.6rem; }

/* ---------- Alerts / empty states ---------- */
div[data-testid="stAlert"]{ border-radius:12px; }
.empty-state{ background:#fff; border:1.5px dashed var(--border); border-radius:14px;
  padding:2.2rem 2rem; text-align:center; color:var(--muted); box-shadow:none; }
.empty-state .big{ font-size:1.25rem; font-weight:700; color:var(--navy); margin-bottom:.4rem; }
.empty-state code{ font-family:Consolas, "Courier New", monospace; background:#F0F4F5;
  padding:.15rem .45rem; border-radius:6px; color:var(--accent-dark); font-size:.88rem; }
.disclaimer{ background:#FFF7E8; border:1px solid #F0DFC0; border-radius:12px;
  padding:.9rem 1.05rem; font-size:.83rem; color:#7A5B1F; line-height:1.5; }
.info-note{ background:var(--accent-soft); border:1px solid #C8E2E4; border-radius:12px;
  padding:.9rem 1.05rem; font-size:.85rem; color:#1F5B5E; line-height:1.55; }
.about-section{ margin-bottom:.35rem; }
.about-section h4{ color:var(--accent-dark); margin-bottom:.35rem; }
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

setup_plot_style()

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
PAGES = [
    "🏠 Dashboard",
    "👤 Patient Assessment",
    "📊 Model Performance",
    "🔎 Dataset Insights",
    "📈 Analytics",
    "ℹ️ About",
]


def sidebar() -> str:
    st.sidebar.markdown(
        '<div class="sidebar-brand"><div class="sidebar-logo">🩺</div>'
        '<div><div class="sidebar-title">Clinical Risk Assessor</div>'
        '<div class="sidebar-sub">ML Healthcare Analytics</div></div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")

    default_page = st.session_state.get("page", PAGES[0])
    if st.session_state.get("nav_target"):
        st.session_state["nav_radio"] = st.session_state.pop("nav_target")
        default_page = st.session_state["nav_radio"]

    current = st.session_state.get("nav_radio", default_page)
    if current not in PAGES:
        current = PAGES[0]
    st.sidebar.radio("Navigate", PAGES, index=PAGES.index(current), key="nav_radio", label_visibility="collapsed")

    page = st.session_state["nav_radio"]
    st.session_state["page"] = page

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<div class="sidebar-foot">'
        '<span class="edu-badge">Educational Prototype</span>'
        '<div class="sidebar-disclaimer">This application provides machine '
        "learning predictions for educational and analytical purposes only. "
        "It is not a medical diagnosis and should not replace professional "
        "medical advice.</div></div>",
        unsafe_allow_html=True,
    )
    return page


# ---------------------------------------------------------------------------
# Cached data / model loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset ...")
def load_data_cached():
    try:
        return load_dataset()
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner="Loading model ...")
def load_model_cached():
    try:
        return load_model_artifact()
    except FileNotFoundError:
        pass
    try:
        from src.train_model import main as _train
        _train()
        return load_model_artifact()
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_results_cached():
    path = REPORTS_DIR / "model_results.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def dataset_summary(df):
    return describe_dataset(df) if df is not None else None


# ---------------------------------------------------------------------------
# Shared UI helpers
# ---------------------------------------------------------------------------
def page_header(icon: str, title: str, subtitle: str):
    st.markdown(
        f'<div class="page-head"><div class="page-icon">{icon}</div>'
        f'<div><div class="page-title">{title}</div>'
        f'<div class="page-sub">{subtitle}</div></div></div>',
        unsafe_allow_html=True,
    )


def metric_card(container, icon: str, label: str, value, sub: str = ""):
    container.markdown(
        f'<div class="metric-card"><div class="icon">{icon}</div>'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f'<div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str, code_hint: str = ""):
    hint = f'<div style="margin-top:.6rem;">Run <code>{code_hint}</code> to set this up.</div>' if code_hint else ""
    st.markdown(
        f'<div class="empty-state"><div class="big">{title}</div>'
        f"<div>{body}</div>{hint}</div>",
        unsafe_allow_html=True,
    )


def show_disclaimer():
    st.markdown(
        '<div class="disclaimer">⚠️ <strong>Educational Prototype.</strong> '
        "This application provides machine learning predictions for educational and "
        "analytical purposes only. It is not a medical diagnosis and should not "
        "replace professional medical advice or laboratory tests.</div>",
        unsafe_allow_html=True,
    )


def fmt(value, nd=2, as_pct=True) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if as_pct:
        return f"{value * 100:.{nd}f}%"
    return f"{value:.{nd}f}"


def render_comparison_table(results: pd.DataFrame):
    rows_html = []
    best = results.iloc[0]["Model"]
    for _, row in results.iterrows():
        cls = ' class="best"' if row["Model"] == best else ""
        rows_html.append(
            f"<tr{cls}>"
            f"<td>{row['Model']}</td>"
            f"<td>{fmt(row['Accuracy'])}</td>"
            f"<td>{fmt(row['Precision'])}</td>"
            f"<td>{fmt(row['Recall'])}</td>"
            f"<td>{fmt(row['F1-Score'])}</td>"
            f"<td>{fmt(row['ROC-AUC'])}</td>"
            f"<td>{fmt(row['Recall (Diabetes)'])}</td>"
            f"<td>{fmt(row['Selection Score'], as_pct=False)}</td>"
            f"</tr>"
        )
    st.markdown(
        '<table class="comp"><thead><tr>'
        "<th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th>"
        "<th>F1-Score</th><th>ROC-AUC</th><th>Recall (Diabetes)</th><th>Selection Score</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_dashboard():
    df = load_data_cached()
    results = load_results_cached()
    model = load_model_cached()

    st.markdown(
        '<div class="hero">'
        '<span class="tag">ML Healthcare Analytics · Educational Prototype</span>'
        '<h1>Clinical Patient<br>Diagnostic Risk Assessor</h1>'
        '<div class="hero-sub">Machine Learning Based Healthcare Risk Assessment</div>'
        '<div class="hero-desc">Analyze patient health characteristics using trained '
        "machine learning models and generate an educational prediction.</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if st.button("Start Patient Assessment  →", width="stretch"):
        st.session_state["nav_target"] = PAGES[1]
        st.rerun()

    st.markdown("<div style='height:.9rem'></div>", unsafe_allow_html=True)

    summary = dataset_summary(df)
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "🗂️", "Dataset Records", f"{summary['rows']:,}" if summary else "—", "Rows in the dataset")
    n_features = (
        len([f for f in FEATURES if f in df.columns]) if df is not None else len(FEATURES)
    )
    metric_card(c2, "🧩", "Features", n_features if df is not None else "—", "Model input features")
    best_name = results.iloc[0]["Model"] if results is not None and len(results) else ("—" if model is None else model.get("model_name", "—"))
    metric_card(c3, "🏆", "Best Model", best_name, "Selected from evaluation")
    if results is not None and len(results):
        best_acc = results.iloc[0]["Accuracy"]
        metric_card(c4, "🎯", "Model Accuracy", fmt(best_acc), "On held-out test set")
    else:
        metric_card(c4, "🎯", "Model Accuracy", "—", "Train to populate")

    if df is None or results is None or model is None:
        st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
        if df is None:
            empty_state(
                "Dataset not found",
                f"Place the CSV file inside <code>{DATA_DIR}</code> (expected columns: "
                f"gender, age, hypertension, heart_disease, smoking_history, bmi, "
                "HbA1c_level, blood_glucose_level, diabetes).",
            )
        if results is None or model is None:
            empty_state(
                "Model not available yet",
                "The application needs trained models to show results and make predictions.",
                "python src/train_model.py",
            )
        st.markdown("<div style='height:.9rem'></div>", unsafe_allow_html=True)

    if model is not None:
        st.markdown('<div class="section-title">Best Performing Model</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="card-sub">Selection score {fmt(model.get("selection_score"), as_pct=False)} — '
            "weights Recall (35%) most heavily because missing a diabetic patient is the "
            "costliest error in a healthcare setting.</div>",
            unsafe_allow_html=True,
        )
        m = model.get("metrics", {})
        g1, g2, g3, g4, g5 = st.columns(5)
        metric_card(g1, "🎯", "Accuracy", fmt(m.get("Accuracy")), "Correct predictions")
        metric_card(g2, "⚖️", "Precision", fmt(m.get("Precision")), "Macro-averaged")
        metric_card(g3, "🔎", "Recall", fmt(m.get("Recall")), "Macro-averaged")
        metric_card(g4, "🧮", "F1 Score", fmt(m.get("F1-Score")), "Harmonic mean")
        metric_card(g5, "📈", "ROC-AUC", fmt(m.get("ROC-AUC")), "Discrimination")
        st.markdown(
            f'<div class="info-note">📌 {model.get("model_name")} was trained on '
            f'{model.get("training_samples", 0):,} samples'
            + (f" ({model.get('subset_note')})" if model.get("subset_note") else "")
            + f" and evaluated on a stratified held-out test set. See the Model Performance page for details.</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Project Workflow</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="card-sub">From raw patient data to a transparent risk assessment.</div>',
        unsafe_allow_html=True,
    )
    steps = [
        ("🧑‍⚕️", "Patient Data", "Enter patient characteristics"),
        ("🧹", "Preprocessing", "Clean, encode & scale"),
        ("🤖", "ML Model", "Trained classifier"),
        ("🔮", "Prediction", "Model inference"),
        ("🩺", "Risk Assessment", "Educational output"),
    ]
    cols = st.columns(len(steps) * 2 - 1)
    for i, (icon, title, sub) in enumerate(steps):
        col = cols[i * 2]
        col.markdown(
            f'<div class="flow-step"><div class="n">{icon}</div>'
            f'<div class="t">{title}</div><div style="font-size:.72rem;color:var(--muted)">{sub}</div></div>',
            unsafe_allow_html=True,
        )
        if i < len(steps) - 1:
            cols[i * 2 + 1].markdown(
                '<div class="flow-arrow">↓</div>', unsafe_allow_html=True
            )

    st.markdown("<div style='height:.9rem'></div>", unsafe_allow_html=True)
    show_disclaimer()


def page_assessment():
    page_header("👤", "Patient Assessment", "Enter patient information to generate a model-based assessment.")
    model = load_model_cached()

    if model is None:
        empty_state(
            "Model not available yet",
            "The prediction model has not been trained.",
            "python src/train_model.py",
        )
        show_disclaimer()
        return

    df = load_data_cached()
    features = set(model["features"])
    dtypes = model.get("feature_dtypes", {})

    st.markdown('<div class="form-card">', unsafe_allow_html=True)

    with st.form("patient_assessment"):
        values: dict = {}

        st.markdown('<div class="form-section-title">Section 1 · Patient Information</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if "age" in features:
            values["age"] = c1.number_input(
                "Age", min_value=0.0, max_value=120.0, value=45.0, step=1.0,
                help="Age of the patient in years.",
            )
        if "gender" in features:
            gender_options = GENDER_ORDER
            if df is not None and "gender" in df.columns:
                present = [g for g in GENDER_ORDER if g in set(df["gender"].astype(str))]
                gender_options = present if present else GENDER_ORDER
            values["gender"] = c2.selectbox("Gender", gender_options)

        st.markdown('<div class="form-section-title">Section 2 · Health Information</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if "bmi" in features:
            values["bmi"] = c1.number_input(
                "Body Mass Index (BMI)", min_value=10.0, max_value=100.0, value=27.0,
                step=0.1, help="Weight in kg divided by height in metres squared.",
            )
        if "smoking_history" in features:
            smoke_options = SMOKING_ORDER
            if df is not None and "smoking_history" in df.columns:
                present = [s for s in SMOKING_ORDER if s in set(df["smoking_history"].astype(str))]
                smoke_options = present if present else SMOKING_ORDER
            values["smoking_history"] = c2.selectbox("Smoking History", smoke_options)

        c1, c2 = st.columns(2)
        if "hypertension" in features:
            values["hypertension"] = 1 if c1.radio("Hypertension", ["No", "Yes"], horizontal=True) == "Yes" else 0
        if "heart_disease" in features:
            values["heart_disease"] = 1 if c2.radio("Heart Disease", ["No", "Yes"], horizontal=True) == "Yes" else 0

        st.markdown('<div class="form-section-title">Section 3 · Clinical Measurements</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if "HbA1c_level" in features:
            values["HbA1c_level"] = c1.number_input(
                "HbA1c Level (%)", min_value=3.0, max_value=12.0, value=5.7, step=0.1,
                help="Average blood sugar over the past 2-3 months (%).",
            )
        if "blood_glucose_level" in features:
            values["blood_glucose_level"] = c2.number_input(
                "Blood Glucose Level (mg/dL)", min_value=70, max_value=400, value=140, step=1,
                help="Amount of glucose in the bloodstream at the time of measurement.",
            )

        submitted = st.form_submit_button("Assess Patient")

    st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        if len(values) != len(features):
            st.warning("Please fill in all fields before assessing the patient.")
            return
        sample = {key: values[key] for key in features}
        with st.spinner("Running model prediction ..."):
            try:
                result = predict_single(model, sample)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed: {type(exc).__name__}. Please check the inputs and try again.")
                return

        positive = result["predicted_class"] == 1
        cls = "result-pos" if positive else "result-neg"
        st.markdown(
            f'<div class="result-card {cls}">'
            '<div class="result-label">Patient Assessment Result · Model Prediction</div>'
            f'<div class="big">{result["predicted_label"]}</div>'
            f'<div class="sub">Predicted Class: {result["predicted_class"]}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns([1, 1.4])
        chips = (
            f'<span class="chip">Model Used · {result["model_name"]}</span>'
            + (
                f'<span class="chip">Confidence · {result["confidence"] * 100:.1f}%</span>'
                if result.get("confidence") is not None
                else ""
            )
        )
        c1.markdown(
            f'<div class="card"><div class="card-title">Prediction Details</div>'
            f'<div style="margin-top:.4rem">{chips}</div>'
            f'<div style="font-size:.82rem;color:var(--muted);margin-top:.5rem">'
            f"Estimated probability of diabetes: "
            f"{result['class_probabilities'].get(1, 0) * 100:.1f}%</div></div>",
            unsafe_allow_html=True,
        )

        probs = result.get("class_probabilities", {})
        if probs:
            bars = ""
            for label, prob in sorted(probs.items()):
                name = model.get("label_meaning", {}).get(label, str(label))
                fill_cls = "red" if label == 1 else ""
                bars += (
                    f'<div class="prob-row"><span>{name}</span>'
                    f"<span>{prob * 100:.1f}%</span></div>"
                    f'<div class="prob-bar"><div class="prob-fill {fill_cls}" '
                    f'style="width:{prob * 100:.1f}%"></div></div>'
                )
            c2.markdown(
                f'<div class="card"><div class="card-title">Class Probabilities</div>{bars}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
        show_disclaimer()


def page_performance():
    page_header("📊", "Model Performance", "Compare the performance of trained classification models.")
    results = load_results_cached()
    model = load_model_cached()

    if results is None:
        empty_state(
            "Results not available",
            "The model comparison table has not been generated.",
            "python src/train_model.py",
        )
        return

    st.markdown(
        '<div class="card"><div class="card-title">Model Comparison</div>'
        '<div class="card-sub">Metrics are macro-averaged on the stratified held-out '
        "test set. The best row is highlighted. Selection weights: "
        + " · ".join(f"{k} {int(v * 100)}%" for k, v in SELECTION_WEIGHTS.items())
        + ".</div>",
        unsafe_allow_html=True,
    )
    render_comparison_table(results)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Model Comparison Chart</div>', unsafe_allow_html=True)
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(results))
    width = 0.15
    colors = [ACCENT, GOLD, RED, MUTED, ACCENT_DARK]
    for i, col in enumerate(metric_cols):
        bars = ax.bar(x + i * width, results[col].values, width, label=col, color=colors[i], zorder=3)
        ax.bar_label(bars, fmt="%.3f", fontsize=6.5, padding=1, color=NAVY)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results["Model"], rotation=16, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.legend(ncol=5, fontsize=9, frameon=False, loc="upper right")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")

    c1, c2 = st.columns(2)
    cm_path = FIGURES_DIR / "confusion_matrix_best.png"
    with c1:
        st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
        else:
            st.info("Confusion matrix figure not generated yet. Run the training script.")

    roc_path = FIGURES_DIR / "roc_curve_best.png"
    with c2:
        st.markdown('<div class="section-title">ROC Curve</div>', unsafe_allow_html=True)
        if roc_path.exists():
            st.image(str(roc_path), width="stretch")
        else:
            st.info("ROC curve figure not generated yet. Run the training script.")

    if model is not None:
        best_name = model.get("model_name")
        best_row = results[results["Model"] == best_name].iloc[0] if best_name in set(results["Model"]) else results.iloc[0]
        st.markdown('<div class="section-title">Best Model</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        metric_card(m1, "🏆", "Selected Model", best_name,
                    f"{model.get('training_samples', 0):,} training samples" + (f" ({model.get('subset_note')})" if model.get("subset_note") else ""))
        metric_card(m2, "🧠", "Accuracy", fmt(best_row["Accuracy"]), "Held-out test set")
        metric_card(m3, "🔎", "Recall (Diabetes)", fmt(best_row["Recall (Diabetes)"]), "Detection of positive class")
        st.markdown(
            '<div class="info-note">📌 <strong>Why selected:</strong> the model achieved the highest '
            "combined selection score. The score deliberately weights <strong>Recall (35%)</strong> "
            "most heavily because in a healthcare setting missing a diabetic patient is costlier than "
            "a false alarm; Precision (25%), F1 (20%), ROC-AUC (10%) and Accuracy (10%) follow.</div>",
            unsafe_allow_html=True,
        )
    show_disclaimer()


def page_insights():
    page_header("🔎", "Dataset Insights", "Explore the structure and distributions of the actual dataset.")
    df = load_data_cached()

    if df is None:
        empty_state(
            "Dataset not found",
            f"Place the CSV file inside <code>{DATA_DIR}</code> and reload.",
        )
        return

    summary = dataset_summary(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    metric_card(c1, "🗂️", "Dataset Size", f"{summary['rows']:,}", "Total rows")
    metric_card(c2, "🧩", "Features", summary["columns"], "Columns incl. target")
    metric_card(c3, "🎯", "Target", TARGET_COLUMN, "Binary classification")
    metric_card(c4, "🚫", "Missing Values", f"{summary['missing_values']:,}", "None in this dataset")
    metric_card(c5, "🔁", "Duplicate Rows", f"{summary['duplicate_rows']:,}", "Removed during training")

    st.markdown('<div class="section-title">Target Distribution</div>', unsafe_allow_html=True)
    st.pyplot(plot_target_distribution(df), width="stretch")

    st.markdown('<div class="section-title">Numerical Feature Distributions</div>', unsafe_allow_html=True)
    dists = [
        ("age", "Age Distribution", "Age (years)"),
        ("bmi", "BMI Distribution", "Body Mass Index (kg/m2)"),
        ("blood_glucose_level", "Blood Glucose Distribution", "Blood Glucose Level (mg/dL)"),
        ("HbA1c_level", "HbA1c Distribution", "HbA1c Level (%)"),
    ]
    for i in range(0, 4, 2):
        c1, c2 = st.columns(2)
        col, title, xlabel = dists[i]
        with c1:
            st.pyplot(plot_numeric_distribution(df, col, title, xlabel), width="stretch")
        col, title, xlabel = dists[i + 1]
        with c2:
            st.pyplot(plot_numeric_distribution(df, col, title, xlabel), width="stretch")

    st.markdown('<div class="section-title">Categorical Features vs Diabetes</div>', unsafe_allow_html=True)
    st.pyplot(plot_categorical_distribution(df), width="stretch")
    show_disclaimer()


def page_analytics():
    page_header("📈", "Analytics", "Visual analytics: correlations, importance and risk relationships.")
    df = load_data_cached()
    results = load_results_cached()

    if df is None:
        empty_state(
            "Dataset not found",
            f"Place the CSV file inside <code>{DATA_DIR}</code> and reload.",
        )
        return

    st.markdown('<div class="section-title">Correlation Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="card-sub">Categorical features are label-encoded for the correlation matrix.</div>',
        unsafe_allow_html=True,
    )
    st.pyplot(plot_correlation_heatmap(df), width="stretch")

    st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
    importance_path = REPORTS_DIR / "feature_importance.csv"
    model = load_model_cached()
    if importance_path.exists():
        imp_df = pd.read_csv(importance_path).sort_values("Importance", ascending=False).head(12)[::-1]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(imp_df["Feature"], imp_df["Importance"], color=ACCENT, zorder=3, height=0.62)
        ax.set_title("Feature Importance (Random Forest)")
        ax.set_xlabel("Importance")
        ax.tick_params(axis="y", labelsize=9)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        st.markdown(
            '<div class="info-note">📌 Importance extracted from the Random Forest model '
            "trained during evaluation (one-hot encoded features).</div>",
            unsafe_allow_html=True,
        )
    elif model is not None and model.get("feature_importance"):
        imp = dict(model["feature_importance"])
        top = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:12][::-1]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh([k for k, _ in top], [v for _, v in top], color=ACCENT, zorder=3, height=0.62)
        ax.set_title("Feature Importance (Random Forest)")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
    else:
        st.info("Feature importance is not available. Run the training script to generate it.")

    st.markdown('<div class="section-title">Risk Relationship by Categorical Feature</div>', unsafe_allow_html=True)
    rate_cols = ["smoking_history", "hypertension", "heart_disease", "gender"]
    existing = [c for c in rate_cols if c in df.columns]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, col in zip(axes.ravel(), existing):
        rate = (
            df.groupby(col)[TARGET_COLUMN].mean().sort_values()
        )
        order = None
        if col == "smoking_history":
            order = [s for s in SMOKING_ORDER if s in rate.index]
            rate = rate.reindex(order).dropna()
        elif col == "gender":
            order = [g for g in GENDER_ORDER if g in rate.index]
            rate = rate.reindex(order).dropna()
        bars = ax.barh(rate.index.astype(str), rate.values * 100, color=ACCENT, zorder=3, height=0.6)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=2, color=NAVY)
        ax.set_title(f"Diabetes Rate by {col.replace('_', ' ').title()}")
        ax.set_xlabel("Diabetes Rate (%)")
        ax.set_xlim(0, rate.values.max() * 100 * 1.25 + 2)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")

    if results is not None and len(results):
        st.markdown('<div class="section-title">Model Performance Snapshot</div>', unsafe_allow_html=True)
        snap = results[["Model", "Accuracy", "Recall", "ROC-AUC", "Selection Score"]].set_index("Model")
        st.dataframe(snap.style.format("{:.3f}"), width="stretch")
        st.markdown(
            '<div class="card-sub">See the <strong>Model Performance</strong> page for the full comparison, '
            "confusion matrix and ROC curve.</div>",
            unsafe_allow_html=True,
        )
    show_disclaimer()


def page_about():
    page_header("ℹ️", "About the Project", "A transparent, educational machine learning prototype.")

    def section(title, body_html):
        st.markdown(
            f'<div class="card about-section"><div class="card-title">{title}</div>'
            f"<div style='font-size:.92rem;line-height:1.6'>{body_html}</div></div>",
            unsafe_allow_html=True,
        )

    section(
        "Project Overview",
        "The <strong>Clinical Patient Diagnostic Risk Assessor</strong> is an educational machine "
        "learning web application that analyzes patient health characteristics and returns a "
        "model-based risk assessment. It trains five classical classifiers on a public diabetes "
        "prediction dataset, selects the best model using a recall-weighted scoring scheme, and "
        "exposes the results through a polished healthcare dashboard.",
    )
    section(
        "Problem Statement",
        "Diabetes is a widespread chronic condition whose early detection dramatically improves "
        "outcomes. Manually reviewing patient records to flag at-risk individuals is slow and "
        "inconsistent. A machine learning model trained on demographic, lifestyle and clinical "
        "measurements can assist in quickly screening patient records and highlighting individuals "
        "who may warrant further clinical evaluation.",
    )
    section(
        "Existing System",
        "Traditional screening relies primarily on manual clinical judgment and laboratory tests. "
        "While reliable, this approach does not scale to population-level screening and cannot "
        "automatically prioritize records by predicted risk. Many existing ML demos train on a "
        "single model and do not compare alternatives or expose explainable results.",
    )
    section(
        "Proposed System",
        "A web-based application that (1) cleans and pre-processes the dataset without data leakage, "
        "(2) trains and compares five classifiers with reproducible seeds, (3) selects the best model "
        "using a recall-weighted score suited to healthcare, (4) saves a reusable pipeline "
        "(pre-processing + model), and (5) lets a user enter patient information to obtain an "
        "educational prediction with class probabilities.",
    )
    section(
        "Objectives",
        "<ul>"
        "<li>Build a reproducible ML pipeline (load → clean → preprocess → train → evaluate → save).</li>"
        "<li>Compare Logistic Regression, Decision Tree, Random Forest, KNN and SVM fairly.</li>"
        "<li>Select the best model with a recall-first scoring scheme.</li>"
        "<li>Expose results through a polished, professional dashboard.</li>"
        "<li>Keep the prototype transparent about its educational, non-clinical purpose.</li>"
        "</ul>",
    )
    section(
        "Machine Learning Methodology",
        "<ol>"
        "<li><strong>Data cleaning:</strong> remove duplicate rows, normalise dtypes.</li>"
        "<li><strong>Pre-processing:</strong> median imputation + standard scaling for numerics, "
        "one-hot encoding for categoricals, passthrough for binary flags.</li>"
        "<li><strong>Splitting:</strong> stratified 80/20 train-test split (fixed random state).</li>"
        "<li><strong>Training:</strong> five classifiers with class balancing.</li>"
        "<li><strong>Evaluation:</strong> accuracy, macro precision/recall/F1, ROC-AUC, "
        "confusion matrix and ROC curves.</li>"
        "<li><strong>Selection:</strong> recall-weighted score; the winning pipeline is saved to "
        "<code>models/best_model.pkl</code> with its pre-processing steps.</li>"
        "</ol>",
    )
    section(
        "Technologies Used",
        "Python 3 · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit · Joblib",
    )
    section(
        "Limitations",
        "<ul>"
        "<li>The dataset is a synthetic/public research sample, not real patient records.</li>"
        "<li>It is heavily imbalanced (about 8.5% positive), which affects model behavior.</li>"
        "<li>Only eight attributes are used; real diagnosis needs laboratory tests and expert review.</li>"
        "<li>SVM is trained on a capped stratified subset for computational feasibility.</li>"
        "</ul>",
    )
    section(
        "Ethical Considerations",
        "<ul>"
        "<li>This is an <strong>educational prototype, not a medical device</strong>.</li>"
        "<li>It must not replace doctors, laboratory tests, or professional judgment.</li>"
        "<li>Predictions may be biased by the training data; results need clinical validation.</li>"
        "<li>Patient data should be handled with privacy and security best practices.</li>"
        "<li>Human oversight is mandatory before any real-world use.</li>"
        "</ul>",
    )
    section(
        "Future Scope",
        "External validation on real clinical data, additional features, model interpretability "
        "(SHAP), calibration tuning, threshold optimization with cost-sensitive evaluation, "
        "and a secure multi-user deployment.",
    )
    section(
        "Learning Outcomes",
        "End-to-end ML workflow, data pre-processing and leakage awareness, model comparison and "
        "selection, evaluation metrics in imbalanced settings, professional UI development with "
        "Streamlit, and responsible-AI communication.",
    )
    section(
        "References",
        "Diabetes Prediction Dataset (public, Kaggle) — features: gender, age, hypertension, "
        "heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level, diabetes. "
        "Scikit-learn documentation for pipelines, metrics and model APIs.",
    )
    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
    show_disclaimer()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    page = sidebar()
    if page == PAGES[1]:
        page_assessment()
    elif page == PAGES[2]:
        page_performance()
    elif page == PAGES[3]:
        page_insights()
    elif page == PAGES[4]:
        page_analytics()
    elif page == PAGES[5]:
        page_about()
    else:
        page_dashboard()


if __name__ == "__main__":
    main()
