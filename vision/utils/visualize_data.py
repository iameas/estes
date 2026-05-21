from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(
    root="vision/data/BreakHis_v1/histology_slides/breast",
    transform=transform
)

dataloader = DataLoader(
    dataset,
    batch_size=6,
    shuffle=True
)

images, labels = next(iter(dataloader))

fig, axes = plt.subplots(1, 6, figsize=(15, 5))

for i in range(6):

    image = images[i].permute(1, 2, 0)

    axes[i].imshow(image)

    axes[i].set_title(
        dataset.classes[labels[i]]
    )

    axes[i].axis("off")

plt.tight_layout()
plt.show()