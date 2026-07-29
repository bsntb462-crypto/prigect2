import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix

# =====================================
# Page Config
# =====================================

st.set_page_config(
    page_title="Model Performance",
    page_icon="📊",
    layout="wide"
)

with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# =====================================
# Title
# =====================================

st.title("📊 Model Performance")

st.write(
    "Evaluation results of the trained Machine Learning models."
)

st.divider()

# =====================================
# Metrics
# =====================================

st.subheader(" Best Model Metrics")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", "85.33%")
c2.metric("Precision", "85.71%")
c3.metric("Recall", "88.24%")
c4.metric("F1 Score", "86.96%")

st.divider()

# =====================================
# Comparison Table
# =====================================

results = pd.DataFrame({
    "Model": [
        "Random Forest",
        "Logistic Regression",
        "XGBoost"
    ],
    "Accuracy": [85.33,84.24,84.24],
    "Precision": [85.71,84.11,84.11],
    "Recall": [88.24,88.24,88.24],
    "F1 Score": [86.96,86.12,86.12],
    "ROC AUC": [91.42,92.53,90.53]
})

st.subheader("📋 Model Comparison")

st.dataframe(
    results,
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================
# Charts
# =====================================

left, right = st.columns(2)

# -----------------------------
# Confusion Matrix
# -----------------------------

with left:

    st.subheader(" Confusion Matrix")

    y_test = joblib.load("y_test.pkl")
    y_pred = joblib.load("y_pred.pkl")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease","Disease"],
        yticklabels=["No Disease","Disease"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

# -----------------------------
# Feature Importance
# -----------------------------

with right:

    st.subheader("🌳 Feature Importance")

    model = joblib.load("model.pkl")
    features = joblib.load("features.pkl")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(6,4))

    sns.barplot(
        data=importance.head(10),
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_xlabel("Importance")
    ax.set_ylabel("")

    st.pyplot(fig)

st.divider()

# =====================================
# Conclusion
# =====================================

st.success("""
### 🏆 Best Model

Random Forest was selected as the final model because it achieved the best balance between:

- Accuracy: **85.33%**
- Precision: **85.71%**
- Recall: **88.24%**
- F1 Score: **86.96%**
""")