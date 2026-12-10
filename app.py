
# Step 11: AquaSense AI - Enterprise Water Quality Dashboard
# Purpose: Professional ANN-based water potability prediction dashboard.

import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Step 1: Page Configuration
st.set_page_config(
    page_title="AquaSense AI | Water Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Step 2: Enterprise Theme Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FA;
}

[data-testid="stSidebar"] {
    background: #102B3F;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #365367;
}

.main .block-container {
    padding: 2rem 2.5rem 2rem 2.5rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #102B3F, #176B70);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 31px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #D8ECEC;
    font-size: 14px;
}

.section-title {
    color: #173B50;
    font-size: 21px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 15px;
}

.kpi-card {
    background: white;
    border: 1px solid #E2EAF0;
    border-radius: 13px;
    padding: 19px;
    min-height: 115px;
    box-shadow: 0 3px 12px rgba(20,50,70,0.04);
}

.kpi-label {
    color: #718397;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #173B50;
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
}

.kpi-note {
    color: #16877D;
    font-size: 11px;
    margin-top: 5px;
}

.panel {
    background: white;
    border: 1px solid #E2EAF0;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 18px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #147D78;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #105F5B;
    color: white;
    border: none;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2EAF0;
    padding: 15px;
    border-radius: 12px;
}

h1, h2, h3 {
    color: #173B50;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# Step 3: Load ANN Model and Scaler
@st.cache_resource
def load_model_files():
    model = tf.keras.models.load_model("Water_Quality_ANN.keras")
    scaler = joblib.load("water_quality_scaler.pkl")
    return model, scaler

model, scaler = load_model_files()

# Step 4: Load Dataset
DATA_URL = (
    "https://raw.githubusercontent.com/sudesokin/"
    "Water-Quality-Analysis-and-Forecasting/main/"
    "dataset/water_potability.csv"
)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_URL)

# Step 5: Sidebar Navigation
with st.sidebar:
    st.markdown("# 💧 AquaSense AI")
    st.caption("WATER INTELLIGENCE PLATFORM")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Water Prediction", "Analytics", "Model Information"],
        label_visibility="visible"
    )

    st.divider()
    st.markdown("### SYSTEM STATUS")
    st.success("ANN Model Loaded")
    st.success("Scaler Connected")
    st.caption("Platform Version 1.0")
    st.caption("Academic Data Science Project")

# Step 6: Dashboard Header
st.markdown("""
<div class="hero">
    <h1>AquaSense AI</h1>
    <p>Enterprise Water Quality Intelligence & Prediction Platform</p>
    <p>Artificial Neural Network | Predictive Analytics | Water Potability</p>
</div>
""", unsafe_allow_html=True)

# Step 7: Load Dataset Safely
try:
    df = load_dataset()
    dataset_available = True
except Exception:
    df = pd.DataFrame()
    dataset_available = False

# Step 8: Overview Page
if page == "Overview":

    st.markdown('<div class="section-title">Platform Overview</div>',
                unsafe_allow_html=True)

    if dataset_available:
        total = len(df)
        potable = int((df["Potability"] == 1).sum())
        not_potable = int((df["Potability"] == 0).sum())
    else:
        total = potable = not_potable = 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">DATASET SAMPLES</div>
            <div class="kpi-value">{total:,}</div>
            <div class="kpi-note">Dataset records</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">POTABLE SAMPLES</div>
            <div class="kpi-value">{potable:,}</div>
            <div class="kpi-note">Class 1</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">NOT POTABLE</div>
            <div class="kpi-value">{not_potable:,}</div>
            <div class="kpi-note">Class 0</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">TEST ACCURACY</div>
            <div class="kpi-value">65.55%</div>
            <div class="kpi-note">Previously evaluated model</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">System Capabilities</div>',
                unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="panel">
            <h3>AI Prediction Engine</h3>
            <p>ANN-based binary classification of water samples using nine input parameters.</p>
            <p>Model: Dense 16 → Dense 8 → Dense 1</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
            <h3>Data Analytics Engine</h3>
            <p>Interactive dataset exploration, class distribution and water parameter analysis.</p>
            <p>Technology: Pandas + Plotly</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("Educational decision-support system. Predictions do not replace laboratory water testing.")

# Step 9: Water Prediction Page
elif page == "Water Prediction":

    st.markdown('<div class="section-title">Water Quality Assessment</div>',
                unsafe_allow_html=True)

    st.write("Enter the nine water quality parameters to evaluate a sample.")

    with st.form("water_prediction_form"):

        st.markdown("#### Physical & Chemical Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            ph = st.number_input("pH", 0.0, 14.0, 7.0)
            hardness = st.number_input("Hardness", 0.0, 10000.0, 196.0)
            solids = st.number_input("Solids", 0.0, 100000.0, 22000.0)

        with col2:
            chloramines = st.number_input("Chloramines", 0.0, 1000.0, 7.0)
            sulfate = st.number_input("Sulfate", 0.0, 10000.0, 333.0)
            conductivity = st.number_input("Conductivity", 0.0, 10000.0, 426.0)

        with col3:
            organic_carbon = st.number_input("Organic Carbon", 0.0, 1000.0, 14.0)
            trihalomethanes = st.number_input("Trihalomethanes", 0.0, 1000.0, 66.0)
            turbidity = st.number_input("Turbidity", 0.0, 1000.0, 4.0)

        submitted = st.form_submit_button(
            "Analyze Water Quality",
            use_container_width=True
        )

    if submitted:

        # Preserve original ANN training feature order
        input_data = np.array([[
            ph, hardness, solids, chloramines, sulfate,
            conductivity, organic_carbon, trihalomethanes, turbidity
        ]])

        # Original scaling and prediction logic
        scaled_input = scaler.transform(input_data)
        probability = float(model.predict(scaled_input, verbose=0)[0][0])

        prediction = 1 if probability > 0.5 else 0

        st.markdown('<div class="section-title">Assessment Results</div>',
                    unsafe_allow_html=True)

        r1, r2 = st.columns([1.3, 1])

        with r1:
            if prediction == 1:
                st.success("POTABLE — Model predicts the Potable class.")
            else:
                st.error("NOT POTABLE — Model predicts the Not Potable class.")

            st.caption("This is a model classification, not a laboratory certification.")

        with r2:
            st.metric("Model Probability", f"{probability * 100:.2f}%")
            st.progress(probability)

        st.caption(
            "Probability represents the ANN's estimated probability "
            "for the Potable class. It is not a measure of actual water safety."
        )

# Step 10: Analytics Page
elif page == "Analytics":

    st.markdown('<div class="section-title">Water Quality Analytics</div>',
                unsafe_allow_html=True)

    if dataset_available:

        potable = int((df["Potability"] == 1).sum())
        not_potable = int((df["Potability"] == 0).sum())

        col1, col2 = st.columns(2)

        with col1:
            pie = px.pie(
                names=["Not Potable", "Potable"],
                values=[not_potable, potable],
                hole=0.58,
                title="Water Potability Distribution",
                color_discrete_sequence=["#E47C68", "#159B8B"]
            )
            pie.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font_color="#173B50"
            )
            st.plotly_chart(pie, use_container_width=True)

        with col2:
            feature = st.selectbox(
                "Select Water Parameter",
                [
                    "ph", "Hardness", "Solids", "Chloramines",
                    "Sulfate", "Conductivity", "Organic_carbon",
                    "Trihalomethanes", "Turbidity"
                ]
            )

            fig = px.histogram(
                df,
                x=feature,
                color="Potability",
                marginal="box",
                title=f"{feature} Distribution",
                color_discrete_sequence=["#E47C68", "#159B8B"]
            )

            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font_color="#173B50"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Dataset Summary")
        st.dataframe(
            df.describe().round(2),
            use_container_width=True
        )

    else:
        st.warning("Dataset unavailable. Please check your internet connection.")

# Step 11: Model Information Page
elif page == "Model Information":

    st.markdown('<div class="section-title">ANN Model Information</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    c1.metric("Architecture", "ANN")
    c2.metric("Test Accuracy", "65.55%")
    c3.metric("Input Features", "9")

    st.markdown("#### Neural Network Architecture")

    st.code("""
Input Layer       : 9 Features
Hidden Layer 1    : Dense (16 neurons)
Hidden Layer 2    : Dense (8 neurons)
Output Layer      : Dense (1 neuron)
Activation        : ReLU / Sigmoid
Optimizer         : Adam
Loss Function     : Binary Crossentropy
Epochs            : 50
Batch Size        : 32
    """)

    st.markdown("#### Model Assets")

    st.success("Water_Quality_ANN.keras — Loaded")
    st.success("water_quality_scaler.pkl — Loaded")

    st.info(
        "The model was previously evaluated with 65.55% test accuracy. "
        "This performance is not a guarantee of real-world water safety."
    )

# Step 12: Footer
st.divider()

st.markdown("""
<div style="text-align:center; padding:15px; color:#718397;">
    <b>AquaSense AI</b> | Water Quality Intelligence Platform<br>
    Artificial Neural Network | Streamlit | TensorFlow | Plotly<br>
    Academic Data Science Project
</div>
""", unsafe_allow_html=True)
