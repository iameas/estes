import streamlit as st
import shap
import numpy as np
import joblib
import matplotlib.pyplot as plt

model = joblib.load("models/estes_ai_pipeline.pkl")


def show_shap_explanation(input_data_dict):

    st.subheader("AI Explanation (Why this prediction?)")

    input_array = np.array([list(input_data_dict.values())])

    explainer = shap.TreeExplainer(model.named_steps["model"])

    shap_values = explainer.shap_values(input_array)

    fig = plt.figure()
    shap.summary_plot(
        shap_values,
        input_array,
        feature_names=list(input_data_dict.keys()),
        show=False
    )

    st.pyplot(fig)