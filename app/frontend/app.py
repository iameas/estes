import streamlit as st
import requests

from components.input_form import patient_input_form
from components.prediction_card import show_prediction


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

    else:
        st.error("API connection failed.")