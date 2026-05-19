import streamlit as st
import requests

from components.input_form import patient_input_form
from components.prediction_card import show_prediction
from components.risk_gauge import show_risk_gauge
from components.shap_explainer import show_shap_explanation


st.set_page_config(
    page_title="Estes AI",
    layout="wide"
)

st.title("Estes AI")
st.subheader("AI-Powered Breast Cancer Decision Support System")

data = patient_input_form()

if st.button("Run AI Prediction"):

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json=data
    )

    if response.status_code == 200:

        result = response.json()

        show_prediction(
            result["prediction"],
            result["probability"]
        )

        show_risk_gauge(result["probability"])
        show_shap_explanation(data)

    else:
        st.error("API connection failed.")