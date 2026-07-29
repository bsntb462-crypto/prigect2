import streamlit as st
import pandas as pd
import joblib

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="wide"
)

# ----------------------------
# Load CSS
# ----------------------------
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ----------------------------
# Load Model
# ----------------------------
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

# ----------------------------
# Title
# ----------------------------
st.title("🫀 Heart Disease Prediction")
st.markdown(
    "Predict the likelihood of heart disease based on patient clinical information."
)

st.divider()

# ============================
# Patient Information
# ============================

with st.container(border=True):

    st.subheader("🩺 Patient Information")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=20,
            max_value=100,
            value=50
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=80,
            max_value=220,
            value=120
        )

        chol = st.number_input(
            "Cholesterol",
            min_value=50,
            max_value=650,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [False, True]
        )

        thalch = st.number_input(
            "Maximum Heart Rate",
            min_value=50,
            max_value=220,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [False, True]
        )

    with col2:

        oldpeak = st.number_input(
            "Oldpeak",
            min_value=0.0,
            max_value=6.5,
            value=1.0
        )

        ca = st.slider(
            "Number of Major Vessels",
            0,
            3,
            0
        )

        sex = st.selectbox(
            "Sex",
            ["Female", "Male"]
        )

        dataset = st.selectbox(
            "Dataset",
            [
                "Cleveland",
                "Hungary",
                "Switzerland",
                "VA Long Beach"
            ]
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [
                "asymptomatic",
                "atypical angina",
                "non-anginal",
                "typical angina"
            ]
        )

        restecg = st.selectbox(
            "Rest ECG",
            [
                "lv hypertrophy",
                "normal",
                "st-t abnormality"
            ]
        )

        slope = st.selectbox(
            "ST Slope",
            [
                "downsloping",
                "flat",
                "upsloping"
            ]
        )

        thal = st.selectbox(
            "Thal",
            [
                "fixed defect",
                "normal",
                "reversable defect"
            ]
        )

st.write("")

# ============================
# Predict Button
# ============================

if st.button(" Predict", use_container_width=True):

    input_df = pd.DataFrame(
        0,
        index=[0],
        columns=features
    )

    # Numerical Features
    input_df["age"] = age
    input_df["trestbps"] = trestbps
    input_df["chol"] = chol
    input_df["fbs"] = int(fbs)
    input_df["thalch"] = thalch
    input_df["exang"] = int(exang)
    input_df["oldpeak"] = oldpeak
    input_df["ca"] = ca

    # One-Hot Encoding
    if sex == "Male":
        input_df["sex_Male"] = 1

    if dataset == "Hungary":
        input_df["dataset_Hungary"] = 1
    elif dataset == "Switzerland":
        input_df["dataset_Switzerland"] = 1
    elif dataset == "VA Long Beach":
        input_df["dataset_VA Long Beach"] = 1

    if cp == "atypical angina":
        input_df["cp_atypical angina"] = 1
    elif cp == "non-anginal":
        input_df["cp_non-anginal"] = 1
    elif cp == "typical angina":
        input_df["cp_typical angina"] = 1

    if restecg == "normal":
        input_df["restecg_normal"] = 1
    elif restecg == "st-t abnormality":
        input_df["restecg_st-t abnormality"] = 1

    if slope == "flat":
        input_df["slope_flat"] = 1
    elif slope == "upsloping":
        input_df["slope_upsloping"] = 1

    if thal == "normal":
        input_df["thal_normal"] = 1
    elif thal == "reversable defect":
        input_df["thal_reversable defect"] = 1

    # Prediction
    with st.spinner("Analyzing patient data..."):

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][prediction]

    st.divider()
    st.subheader("🩺 Prediction Result")

    if prediction == 1:
        st.error("❤️ **Heart Disease Detected**")
        st.info(
            "The model predicts that the patient is likely to have heart disease. "
            "This prediction should be confirmed by a qualified healthcare professional."
        )
    else:
        st.success("💚 **No Heart Disease Detected**")
        st.info(
            "The model predicts that the patient is unlikely to have heart disease."
        )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Prediction",
            "Positive" if prediction else "Negative"
        )

    with col2:
        st.metric(
            "Confidence",
            f"{probability * 100:.2f}%"
        )

    with st.expander("📋 Patient Input Summary"):
        st.dataframe(input_df.T, use_container_width=True)