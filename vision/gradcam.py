import torch
import torch.nn as nn

from torchvision import transforms
from PIL import Image

import matplotlib.pyplot as plt
import numpy as np

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

image_path = r"C:\Users\USER\Desktop\estes\vision\data\BreaKHis_v1\histology_slides\breast\malignant\SOB\lobular_carcinoma\SOB_M_LC_14-13412\100X\SOB_M_LC-14-13412-100-015.png" # You can replace with your test image

image = Image.open(image_path).convert("RGB")

rgb_image = np.array(image.resize((224, 224))) / 255.0

input_tensor = transform(image).unsqueeze(0).to(device)

target_layer = model.conv_layers[3]

cam = GradCAM(
    model=model,
    target_layers=[target_layer]
)

targets = [ClassifierOutputTarget(1)]

grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=targets
)[0]
 
visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)

plt.imshow(visualization)
plt.axis("off")
plt.title("Grad-CAM Visualization")
plt.show()