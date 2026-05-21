import requests
import torch
from torchvision import transforms
from PIL import Image

from fusion.fusion_engine import EstesFusionEngine

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

fusion_engine = EstesFusionEngine()

def get_clinical_prediction(patient_data):

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json=patient_data
    )

    result = response.json()

    return result["probability"]

def get_image_prediction(model, image_path, device):

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        malignant_prob = probs[0][1].item()

    return malignant_prob

def run_fusion(model, patient_data, image_path, device):

    clinical_prob = get_clinical_prediction(patient_data)
    image_prob = get_image_prediction(model, image_path, device)

    result = fusion_engine.combine(clinical_prob, image_prob)

    return result