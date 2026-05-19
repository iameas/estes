import streamlit as st
import shap
import numpy as np
import joblib

model = joblib.load("models/estes_ai_pipeline.pkl")


def show_shap_explanation(input_data_dict):

    st.subheader("AI Explanation (Why this prediction?)")

    input_array = np.array([list(input_data_dict.values())])

    explainer = shap.Explainer(model.named_steps["model"])

    shap_values = explainer(input_array)

    st.set_option('deprecation.showPyplotGlobalUse', False)
    st.pyplot(shap.plots.waterfall(shap_values[0]))