import streamlit as st


def show_prediction(prediction, probability):

    if prediction == 1:
        st.error("High Cancer Risk Detected")
    else:
        st.success("Low Cancer Risk")

    st.metric(
        label="Prediction Probability",
        value=f"{probability:.2%}"
    )