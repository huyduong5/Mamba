"""Local + SSM block (Phase 5C / RG-inspired from Mamba-YOLO).

Depthwise local path + SelectiveScanGate path, fused with residual gate.
Kept capacity-aware via local_ratio (channels for local branch).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .gate_utils import ChannelGate
from .ssg import SelectiveScanGate


class LocalSSGBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        scan_strategy: str = "row_major",
        local_ratio: float = 0.5,
        merge_mode: str = "conv1d",
    ):
        super().__init__()
        self.d_model = d_model
        local_ch = max(1, int(d_model * local_ratio))
        g = math.gcd(d_model, local_ch) or 1

        self.local = nn.Sequential(
            nn.Conv2d(d_model, local_ch, kernel_size=3, padding=1, groups=g),
            nn.BatchNorm2d(local_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(local_ch, d_model, kernel_size=1),
        )
        self.ssg = SelectiveScanGate(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_strategy=scan_strategy,
            merge_mode=merge_mode,
        )
        self.fuse = nn.Conv2d(d_model * 2, d_model, kernel_size=1)
        self.gate = ChannelGate(d_model)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        local_out = self.local(feat)
        ssg_out = self.ssg(feat)
        ssg_delta = ssg_out - feat
        fused = self.fuse(torch.cat([local_out, ssg_delta], dim=1))
        return feat + self.gate(feat) * fused

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
