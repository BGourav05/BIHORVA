
"""BIHORVA - Intelligent Industrial Operations & Predictive Maintenance Platform."""

import streamlit as st

st.set_page_config(
    page_title="BIHORVA | Industrial Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- CUSTOM STYLING --------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 2.2rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #10243a, #174b64);
        color: white;
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        color: white;
    }

    .hero p {
        font-size: 1.08rem;
        color: #d7e8f2;
        margin-bottom: 0;
    }

    .section-card {
        padding: 1.2rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        min-height: 175px;
    }

    .section-card h3 {
        margin-top: 0;
    }

    .muted {
        color: #8b949e;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.title("⚙️ BIHORVA")
    st.caption("Industrial Intelligence Platform")
    st.divider()

    st.markdown("### Platform")
    st.markdown("Predictive Maintenance")
    st.markdown("Machine Health Monitoring")
    st.markdown("AI-Based Anomaly Detection")

    st.divider()
    st.caption("BIHORVA | Project Dashboard")
    st.caption("Version 1.0")

# -------------------- HERO SECTION --------------------

st.markdown(
    """
    <div class="hero">
        <h1>BIHORVA</h1>
        <p>
            Intelligent Industrial Operations
            &amp; Predictive Maintenance Platform
        </p>
        <br>
        <p>
            Transforming machine sensor data into actionable
            operational intelligence through machine learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------- INTRODUCTION --------------------

st.subheader("Platform Overview")

st.write(
    """
    BIHORVA is an intelligent machine-health analysis platform
    designed to demonstrate how machine learning can support
    predictive maintenance.

    It combines supervised failure prediction, unsupervised
    anomaly detection, and SHAP-based model explainability.
    """
)

# -------------------- MODULE CARDS --------------------

st.subheader("Core Intelligence Modules")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="section-card">
            <h3>🖥️ Machine Health</h3>
            <p>
                Explore machine sensor readings, operational
                characteristics, and machine-health indicators.
            </p>
            <p class="muted">Sensor monitoring and data analysis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="section-card">
            <h3>🤖 Failure Prediction</h3>
            <p>
                Estimate machine failure probability using the
                trained classification model and inspect SHAP
                explanations.
            </p>
            <p class="muted">Supervised machine learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class="section-card">
            <h3>🔍 Anomaly Detection</h3>
            <p>
                Identify unusual sensor patterns using the
                Isolation Forest anomaly detection model.
            </p>
            <p class="muted">Unsupervised machine learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------- MODEL ARCHITECTURE --------------------

st.divider()
st.subheader("BIHORVA Intelligence Pipeline")

st.markdown(
    """
    ```text
    Industrial Sensor Dataset
              |
              v
       Data Processing
              |
              v
       Feature Engineering
              |
        +-----+------+
        |            |
        v            v
    Failure       Anomaly
    Prediction    Detection
        |            |
        v            v
    Failure       Anomaly
    Probability   Score
        |            |
        +-----+------+
              |
              v
       SHAP Explainability
              |
              v
       Machine Health Insights
    ```
    """
)

# -------------------- DATASET INFORMATION --------------------

st.divider()
st.subheader("Project Dataset")

col1, col2 = st.columns(2)

with col1:
    st.metric("Dataset", "AI4I 2020")
    st.caption("UCI Predictive Maintenance benchmark dataset")

with col2:
    st.metric("Dataset Records", "10,000")
    st.caption("Synthetic benchmark observations")

st.info(
    """
    **Research prototype notice:** BIHORVA currently uses the
    UCI AI4I 2020 synthetic benchmark dataset. Its predictions
    are intended for demonstration and research, not as a
    certified industrial safety or maintenance system.
    """
)

# -------------------- FOOTER --------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <p><b>BIHORVA</b> | Intelligent Industrial Operations</p>
        <p class="muted">
            Machine Learning · Predictive Maintenance · Explainable AI
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
