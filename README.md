# AquaSense AI – Water Quality Prediction Using Deep Learning

## Project Overview

AquaSense AI is an Artificial Neural Network (ANN)-based deep learning application that analyzes water quality parameters and predicts whether a water sample is potentially suitable for drinking (Potable or Not Potable).

The project combines deep learning with an interactive, enterprise-style Streamlit dashboard to make water quality prediction and analysis accessible.

## Live Demo
# Step 2: New AquaSense AI Demo URL
https://water-quality-prediction-ann-wqswyjigb7ruagebj8mr5t.streamlit.app/

## GitHub Repository

[View Source Code](https://github.com/imrandahri333-sys/Water-Quality-Prediction-ANN)

## Project Objectives

- Analyze important water quality parameters.
- Develop an Artificial Neural Network prediction model.
- Predict whether water is potentially potable or not potable.
- Build a professional and interactive web dashboard.
- Present water quality insights through data visualizations.

## Model Details

- **Model:** Artificial Neural Network (ANN)
- **Architecture:** 9 Input Features → 16 Neurons → 8 Neurons → 1 Output
- **Input Features:** 9
- **Test Accuracy:** 65.55%
- **Framework:** TensorFlow and Keras
- **Feature Scaling:** StandardScaler
- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy
- **Epochs:** 50

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## Key Features

- Professional AquaSense AI dashboard interface.
- Interactive water potability prediction.
- Nine water quality input parameters.
- ANN-based prediction and probability output.
- Dataset analytics and visualizations.
- Model architecture and information section.
- Online accessibility through Streamlit Community Cloud.

## Project Structure

```text
Water-Quality-Prediction-ANN/
├── app.py
├── Water_Quality_ANN.keras
├── water_quality_scaler.pkl
├── requirements.txt
└── README.md
```

## Run Locally

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Run the application**

```bash
streamlit run app.py
```

## Disclaimer

This project is developed for educational and academic purposes. Predictions are model-based estimates and should not replace certified laboratory water quality testing or professional assessment.

## Author

**Imran Ali Dahri**  
BS Data Science Student

[GitHub Profile](https://github.com/imrandahri333-sys)
