import torch
import torch.nn as nn


class ChannelGate(nn.Module):
    def __init__(self, channels: int, init_value: float = -4.0):
        super().__init__()
        self.g = nn.Parameter(torch.full((1, channels, 1, 1), init_value))

    def forward(self, feat):
        return torch.sigmoid(self.g)
