import streamlit as st

def upload_medical_image():

    uploaded_file = st.file_uploader("Upload Histopathology Image", type=["png", "jpg", "jpeg"])

    return uploaded_file