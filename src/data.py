import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# генерация 2D checkerboard data (рис. 4 статья)
def sample_checkerboard(
        num_samples,
        cells_per_dim=4,
        low=-2,
        high=2
):
    cell_size = (high - low) / cells_per_dim
    black_cells = [
        (i, j)
        for i in range(cells_per_dim)
        for j in range(cells_per_dim)
        if (i + j) % 2 == 0
    ]
    selected_cell_ids = torch.randint(len(black_cells), (num_samples,))
    selected_cells = torch.tensor(black_cells)[selected_cell_ids]
    offsets = torch.rand(num_samples, 2)
    samples = low + (selected_cells + offsets) * cell_size
    return samples

def checkerboard_batch_iterator(batch_size, **kwargs):
    while True:
        yield sample_checkerboard(batch_size, **kwargs)

def get_image_transform(image_size=32, channels=1):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5,) * channels,
            std=(0.5,) * channels,
        )
    ])

# Fashion-MNIST
def load_fashion_mnist(batch_size, data_dir="data", image_size=32):
    transform = get_image_transform(image_size, 1)

    train_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        transform=transform,
        download=True,
    )
    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        transform=transform,
        download=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader

def load_cifar10(batch_size, data_dir="data", image_size=32):
    transform = get_image_transform(image_size, 3)

    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        transform=transform,
        download=True,
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        transform=transform,
        download=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader

def image_batch_iterator(dataloader):
    while True:
        for images, _ in dataloader:
            yield images