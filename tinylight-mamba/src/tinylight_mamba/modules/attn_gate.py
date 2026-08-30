import torch
import torch.nn as nn

from .gate_utils import ChannelGate


class AttentionGate(nn.Module):
    def __init__(self, channels: int, reduction_ratio: int = 8):
        super().__init__()
        reduced = max(1, channels // reduction_ratio)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )
        self.gate = ChannelGate(channels)

    def forward(self, feat):
        ca = self.channel_attn(feat)
        avg_out = torch.mean(feat, dim=1, keepdim=True)
        max_out, _ = torch.max(feat, dim=1, keepdim=True)
        sa = self.spatial_attn(torch.cat([avg_out, max_out], dim=1))
        attn_out = feat * ca * sa
        sigma_g = self.gate(feat)
        return feat + sigma_g * attn_out
