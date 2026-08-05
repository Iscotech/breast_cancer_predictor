import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("logistic_regression_model.joblib")
scaler = joblib.load("scaler.joblib")

st.title("👨‍⚕️ Breast Cancer Predictor")
st.write("Enter the cell nucleus measurements to predict whether a tumor is **Malignant** or **Benign**.")

# 1. Feature lists (UPDATED with spaces for 'concave points' to match fit time)
mean_features = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave points_mean", "symmetry_mean", "fractal_dimension_mean"
]
se_features = [
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave points_se", "symmetry_se", "fractal_dimension_se"
]
worst_features = [
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
    "compactness_worst", "concavity_worst", "concave points_worst", "symmetry_worst", "fractal_dimension_worst"
]

feature_columns = mean_features + se_features + worst_features

# 2. Render input boxes in tabs
inputs = {}
tab1, tab2, tab3 = st.tabs(["Mean Features", "Standard Errors (SE)", "Worst Features"])

with tab1:
    col1, col2 = st.columns(2)
    for idx, feature in enumerate(mean_features):
        with col1 if idx % 2 == 0 else col2:
            # Replaces underscores with spaces for cleaner label display
            inputs[feature] = st.number_input(feature.replace("_", " ").title(), value=0.0, format="%.5f")

with tab2:
    col1, col2 = st.columns(2)
    for idx, feature in enumerate(se_features):
        with col1 if idx % 2 == 0 else col2:
            inputs[feature] = st.number_input(feature.replace("_", " ").title(), value=0.0, format="%.5f")

with tab3:
    col1, col2 = st.columns(2)
    for idx, feature in enumerate(worst_features):
        with col1 if idx % 2 == 0 else col2:
            inputs[feature] = st.number_input(feature.replace("_", " ").title(), value=0.0, format="%.5f")

# 3. Preprocessing, Inference, and Output
st.markdown("---")
if st.button("Predict Diagnosis", type="primary"):
    # Convert inputs to DataFrame with exact column ordering and names seen during fit
    input_df = pd.DataFrame([inputs])[feature_columns]
    
    # Apply Standard Scaler transformation
    scaled_inputs = scaler.transform(input_df)
    
    # Get model prediction and class probabilities
    prediction = model.predict(scaled_inputs)[0]
    probabilities = model.predict_proba(scaled_inputs)[0]
    
    # Display Result
    st.subheader("Prediction Output")
    
    if prediction == 1:
        st.error("🚨 **Prediction: Malignant**")
    else:
        st.success("✅ **Prediction: Benign**")
        
    st.write(f"**Confidence Level:** {np.max(probabilities) * 100:.2f}%")
    st.write(f"- Probability Class 0: {probabilities[0] * 100:.2f}%")
    st.write(f"- Probability Class 1: {probabilities[1] * 100:.2f}%")