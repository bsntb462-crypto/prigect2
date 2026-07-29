import streamlit as st

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🫀 Heart Disease Prediction System")

st.markdown("""
Welcome to the **Heart Disease Prediction System**.

This application uses a **Random Forest Classifier** to predict whether a patient is likely to have heart disease based on clinical information.

###  Application Pages

-  **Prediction**
  - Enter patient information and predict heart disease.

- 📊 **Model Performance**
  - View evaluation metrics and compare machine learning models.

- ℹ️ **About**
  - Information about the project, dataset, and algorithms.
""")

st.success(" Best Model: Random Forest")

st.info("""
Dataset: UCI Heart Disease Dataset

Algorithm: Random Forest Classifier

Accuracy: **85.33%**
""")