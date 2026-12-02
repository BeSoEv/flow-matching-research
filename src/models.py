import torch
import torch.nn as nn

class VectorFieldMLP(nn.Module):
    def __init__(
            self,
            data_dim,
            hidden_dim = 512,
            num_hidden_layers = 5):
        super().__init__()
        layers = []
        cur_dim = data_dim + 1  # тк модель получает координаты точки + время
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(cur_dim, hidden_dim))
            layers.append(nn.ReLU())
            cur_dim = hidden_dim
        layers.append(nn.Linear(cur_dim, data_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, t, x):
        t = t.reshape(-1, 1)
        return self.model(torch.cat([x, t], dim=1))

