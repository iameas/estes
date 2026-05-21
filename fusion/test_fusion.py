import sys
import os
sys.path.append(os.path.abspath("."))

import torch
from vision.train import BreastCancerCNN
from fusion.predictor import run_fusion


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = BreastCancerCNN().to(device)
model.load_state_dict(
    torch.load("vision/models/breast_cancer_cnn.pth", map_location=device)
)

patient_data = {
    "radius_mean": 14.0,
    "texture_mean": 20.0,
    "perimeter_mean": 90.0,
    "area_mean": 600.0,
    "smoothness_mean": 0.1,

    "compactness_mean": 0.2,
    "concavity_mean": 0.3,
    "concave_points_mean": 0.1,
    "symmetry_mean": 0.2,
    "fractal_dimension_mean": 0.06,

    "radius_se": 0.4,
    "texture_se": 1.2,
    "perimeter_se": 2.0,
    "area_se": 30.0,
    "smoothness_se": 0.01,

    "compactness_se": 0.02,
    "concavity_se": 0.03,
    "concave_points_se": 0.01,
    "symmetry_se": 0.02,
    "fractal_dimension_se": 0.005,

    "radius_worst": 16.0,
    "texture_worst": 25.0,
    "perimeter_worst": 110.0,
    "area_worst": 800.0,
    "smoothness_worst": 0.15,

    "compactness_worst": 0.3,
    "concavity_worst": 0.4,
    "concave_points_worst": 0.2,
    "symmetry_worst": 0.3,
    "fractal_dimension_worst": 0.08
}


image_path = r"C:\Users\USER\Desktop\estes\vision\data\BreaKHis_v1\histology_slides\breast\malignant\SOB\lobular_carcinoma\SOB_M_LC_14-13412\100X\SOB_M_LC-14-13412-100-015.png" # You can replace with your test image

result = run_fusion(model, patient_data, image_path, device)

print(result)