import torch
import torch.nn as nn

from torchvision import transforms
from PIL import Image

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

class BreastCancerCNN(nn.Module):

    def __init__(self):
        super(BreastCancerCNN, self).__init__()

        self.conv_layers = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(

            nn.Flatten(),

            nn.Linear(32 * 56 * 56, 128),
            nn.ReLU(),

            nn.Linear(128, 2)
        )

    def forward(self, x):

        x = self.conv_layers(x)
        x = self.fc_layers(x)

        return x

model = BreastCancerCNN().to(device)

model.load_state_dict(
    torch.load(
        "vision/models/breast_cancer_cnn.pth",
        map_location=device
    )
)

model.eval()

classes = [
    "benign",
    "malignant"
]

# Testing image 
image_path = r"C:\Users\USER\Desktop\estes\vision\data\BreaKHis_v1\histology_slides\breast\malignant\SOB\lobular_carcinoma\SOB_M_LC_14-13412\100X\SOB_M_LC-14-13412-100-015.png" # You can replace with your test image

image = Image.open(image_path).convert("RGB")

image = transform(image)

image = image.unsqueeze(0).to(device)

with torch.no_grad():

    outputs = model(image)

    _, predicted = torch.max(outputs, 1)

    prediction = classes[predicted.item()]


print(f"Prediction: {prediction}")