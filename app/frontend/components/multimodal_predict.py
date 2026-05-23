import sys 
import os

sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")
))

import torch
import streamlit as st
import tempfile

from fusion.predictor import run_fusion
from vision.model import BreastCancerCNN

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = BreastCancerCNN().to(device)

model.load_state_dict(
    torch.load(
        "vision/models/breast_cancer_cnn.pth",
        map_location=device
    )
)

def run_multimodal_prediction(
    patient_data,
    uploaded_image
):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".png"
    ) as tmp_file:

        tmp_file.write(uploaded_image.read())

        image_path = tmp_file.name

    result = run_fusion(
        model=model,
        patient_data=patient_data,
        image_path=image_path,
        device=device
    )

    return result