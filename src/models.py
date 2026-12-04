import torch
import torch.nn as nn
from guided_diffusion.unet import UNetModel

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


class VectorFieldUNet(nn.Module):
    def __init__(
        self,
        in_channels=1,
        model_channels=256,
        num_res_blocks=2,
        attention_resolutions=(2,),
        channel_mult=(1, 2, 2, 2),
        num_heads=4,
        num_head_channels=64,
    ):
        super().__init__()

        self.model = UNetModel(
            image_size=32,
            in_channels=in_channels,
            model_channels=model_channels,
            out_channels=in_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            dropout=0.0,
            channel_mult=channel_mult,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
        )

    def forward(self, t, x):
        return self.model(x, t * 1000.0)



class VectorFieldCNN(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=32):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(in_channels + 1, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, t, x):
        batch_size, _, height, width = x.shape

        # Представляем время дополнительным каналом
        t = t.reshape(batch_size, 1, 1, 1)
        t = t.expand(batch_size, 1, height, width)

        x = torch.cat([x, t], dim=1)

        return self.model(x)
