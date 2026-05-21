import streamlit as st
import requests

from components.input_form import patient_input_form
from components.prediction_card import show_prediction
from components.risk_gauge import show_risk_gauge
from components.shap_explainer import show_shap_explanation
from components.image_upload import upload_medical_image
from components.multimodal_predict import run_multimodal_prediction

st.set_page_config(
    page_title="Estes AI",
    layout="wide"
)

st.title("Estes AI")
st.subheader("AI-Powered Breast Cancer Decision Support System")

data = patient_input_form()
uploaded_image = upload_medical_image()

if uploaded_image:

    st.image(
        uploaded_image,
        caption="Uploaded Medical Image",
        use_container_width=True
    )

if st.button("Run AI Prediction"):

    if uploaded_image is None:
        st.error("Please upload a medical image.")

    else:

        result = run_multimodal_prediction(
            patient_data=data,
            uploaded_image=uploaded_image
        )

        if result["prediction"] == "malignant":
            st.error("High Cancer Risk Detected")
        else:
            st.success("Low Cancer Risk")

        st.subheader("Prediction Scores")

        st.write(
            f"Clinical Probability: "
            f"{result['clinical_probability']:.2%}"
        )

        st.write(
            f"Image Probability: "
            f"{result['image_probability']:.2%}"
        )

        st.write(
            f"Final Combined Probability: "
            f"{result['final_probability']:.2%}"
        )

        show_risk_gauge(
            result["final_probability"]
        )

        show_shap_explanation(data)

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