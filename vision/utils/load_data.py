from torchvision import datasets, transforms
from torch.utils.data import DataLoader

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
    batch_size=32,
    shuffle=True
)

print("Classes:", dataset.classes)
print("Number of Images:", len(dataset))

images, labels = next(iter(dataloader))

print("Image Batch Shape:", images.shape)
print("Label Batch Shape:", labels.shape)