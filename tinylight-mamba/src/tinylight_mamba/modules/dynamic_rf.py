"""Lightweight dynamic receptive-field pooling (Phase 5B / GMSPPF-lite).

Optional ablation module — not part of core B0–B4 contract.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DynamicRFPool(nn.Module):
    """Multi-kernel max-pool pyramid with learnable Softmax mix."""

    def __init__(self, channels: int, kernels=(5, 9, 13)):
        super().__init__()
        self.channels = channels
        self.pools = nn.ModuleList([
            nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
            for k in kernels
        ])
        self.mix = nn.Parameter(torch.zeros(len(kernels)))
        self.proj = nn.Conv2d(channels * (1 + len(kernels)), channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.mix, dim=0)
        pooled = [w * pool(x) for w, pool in zip(weights, self.pools)]
        cat = torch.cat([x, *pooled], dim=1)
        return self.proj(cat)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
