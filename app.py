
# Step 3: Water Quality ANN Dashboard
# Purpose: Predict water potability using the trained ANN model.

import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Water Quality AI Dashboard",
    page_icon="💧",
    layout="wide"
)

# Load trained model and scaler
@st.cache_resource
def load_model_files():
    model = tf.keras.models.load_model("Water_Quality_ANN.keras")
    scaler = joblib.load("water_quality_scaler.pkl")
    return model, scaler

model, scaler = load_model_files()

# Dashboard heading
st.title("💧 Water Quality Prediction Dashboard")
st.markdown(
    "### Artificial Neural Network (ANN) Based Water Potability Prediction"
)
st.write(
    "Enter the water quality parameters below to predict whether "
    "the water sample is potable or not potable."
)

st.divider()

# Model information
col1, col2, col3 = st.columns(3)

col1.metric("Model", "ANN")
col2.metric("Test Accuracy", "65.55%")
col3.metric("Input Features", "9")

st.info(
    "This is an educational prediction system. "
    "It does not replace laboratory water testing."
)

st.divider()

# Input section
st.subheader("🔬 Enter Water Quality Parameters")

with st.form("water_prediction_form"):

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
        "Predict Water Quality",
        use_container_width=True
    )

# Prediction section
if submitted:

    # Keep the same feature order used during model training
    input_data = np.array([[
        ph,
        hardness,
        solids,
        chloramines,
        sulfate,
        conductivity,
        organic_carbon,
        trihalomethanes,
        turbidity
    ]])

    # Scale input and predict
    scaled_input = scaler.transform(input_data)
    probability = float(model.predict(scaled_input, verbose=0)[0][0])

    prediction = 1 if probability > 0.5 else 0

    st.divider()
    st.subheader("📊 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.success("✅ Predicted Result: POTABLE")
        else:
            st.error("⚠️ Predicted Result: NOT POTABLE")

    with result_col2:
        st.metric("Model Probability", f"{probability * 100:.2f}%")

    st.caption(
        "Probability is the model's estimated probability for the "
        "Potable class, not a laboratory measurement."
    )

# Dataset analytics
st.divider()
st.subheader("📈 Water Quality Dataset Analytics")

DATA_URL = (
    "https://raw.githubusercontent.com/sudesokin/"
    "Water-Quality-Analysis-and-Forecasting/main/"
    "dataset/water_potability.csv"
)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_URL)

try:
    df = load_dataset()

    total_samples = len(df)
    potable_samples = int((df["Potability"] == 1).sum())
    not_potable_samples = int((df["Potability"] == 0).sum())

    a, b, c = st.columns(3)

    a.metric("Total Samples", total_samples)
    b.metric("Potable Samples", potable_samples)
    c.metric("Not Potable Samples", not_potable_samples)

    chart = px.pie(
        df,
        names="Potability",
        title="Potable vs Not Potable Water Samples",
        hole=0.4,
        labels={"Potability": "Water Class"}
    )

    chart.update_traces(
        textinfo="label+percent",
        labels=["Not Potable", "Potable"]
    )

    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Water Parameter Distribution")

    selected_feature = st.selectbox(
        "Select a water parameter",
        [
            "ph", "Hardness", "Solids", "Chloramines",
            "Sulfate", "Conductivity", "Organic_carbon",
            "Trihalomethanes", "Turbidity"
        ]
    )

    histogram = px.histogram(
        df,
        x=selected_feature,
        color="Potability",
        title=f"Distribution of {selected_feature}",
        marginal="box"
    )

    st.plotly_chart(histogram, use_container_width=True)

except Exception as error:
    st.warning("Dataset analytics could not be loaded.")
    st.caption(str(error))

# Footer
st.divider()
st.caption(
    "Water Quality ANN Dashboard | Educational Data Science Project"
)

