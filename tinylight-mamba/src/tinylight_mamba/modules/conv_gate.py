import torch.nn as nn

from .gate_utils import ChannelGate


class ConvGate(nn.Module):
    def __init__(self, channels: int, hidden_channels: int = None):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = channels
        self.conv = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=3, padding=1),
        )
        self.gate = ChannelGate(channels)

    def forward(self, feat):
        conv_out = self.conv(feat)
        sigma_g = self.gate(feat)
        return feat + sigma_g * conv_out
