"""Streamlit web app for the Iris Flower Classification System.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "iris_model.joblib"

st.set_page_config(page_title="Iris Flower Classifier", page_icon="🌸", layout="centered")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return load_iris(as_frame=True)


if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

bundle = load_bundle()
model, class_names, features = bundle["model"], bundle["class_names"], bundle["feature_names"]
iris = load_data()

st.title("🌸 AI-Based Iris Flower Classification")
st.write("A machine learning classifier that predicts the species of an iris flower "
         "from its sepal and petal measurements.")

tab_predict, tab_perf, tab_data = st.tabs(["Predict", "Model performance", "Dataset"])

with tab_predict:
    st.subheader("Enter flower measurements (cm)")
    df = iris.data
    cols = st.columns(2)
    inputs = []
    for i, f in enumerate(features):
        label = f.replace(" (cm)", "").title()
        inputs.append(cols[i % 2].slider(
            label, float(df[f].min()), float(df[f].max()), float(df[f].mean()), 0.1))

    row = pd.DataFrame([inputs], columns=features)
    pred = int(model.predict(row)[0])
    probs = model.predict_proba(row)[0]

    st.success(f"Predicted species: **{class_names[pred].title()}**")
    st.bar_chart(pd.Series(probs, index=[c.title() for c in class_names], name="Probability"))

with tab_perf:
    metrics_path = ROOT / "models" / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        st.write(f"Best model (selected by cross-validation): **{m['best_model']}**")
        st.dataframe(pd.DataFrame(m["results"]).T.rename(
            columns={"cv_accuracy": "CV accuracy", "test_accuracy": "Test accuracy"}))
    for img in ("model_comparison.png", "confusion_matrix.png"):
        p = ROOT / "assets" / img
        if p.exists():
            st.image(str(p))

with tab_data:
    st.write("Classic Iris dataset: 150 samples, 4 features, 3 species (bundled with scikit-learn).")
    full = iris.frame.copy()
    full["species"] = full["target"].map(dict(enumerate(class_names)))
    st.dataframe(full.drop(columns="target"), height=250)

    fx, fy = features[2], features[3]
    fig, ax = plt.subplots(figsize=(6, 4))
    for t, name in enumerate(class_names):
        s = full[full["target"] == t]
        ax.scatter(s[fx], s[fy], label=name.title(), alpha=0.8)
    ax.scatter(inputs[2], inputs[3], marker="*", s=250, c="black", label="Your input")
    ax.set_xlabel(fx)
    ax.set_ylabel(fy)
    ax.legend()
    st.pyplot(fig)
