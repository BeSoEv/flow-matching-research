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
    selected_cell_ids = torch.randint(cells_per_dim * 2, (num_samples,))
    selected_cells = torch.tensor(black_cells)[selected_cell_ids]
    offsets = torch.rand(num_samples, 2)
    samples = low + (selected_cells + offsets) * cell_size
    return samples

# Fashion-MNIST
def load_fashion_mnist(batch_size, data_dir="data"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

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