"""Shallow multi-scale SSG stack (Phase 5B / LGHVSS-inspired).

Applies SelectiveScanGate at shallow scales (typically P2+P3), not deep P5.
Used as B5 / hybrid building block; injection handled by registry.
"""

from __future__ import annotations

import torch.nn as nn

from .ssg import SelectiveScanGate


class ShallowSSGStack(nn.Module):
    """Container of per-scale SSG modules (not a single forward module)."""

    def __init__(
        self,
        channels_map: dict,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        scan_strategy: str = "row_major",
        merge_mode: str = "conv1d",
    ):
        super().__init__()
        self.scales = list(channels_map.keys())
        self.gates = nn.ModuleDict({
            scale: SelectiveScanGate(
                d_model=ch,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                scan_strategy=scan_strategy,
                merge_mode=merge_mode,
            )
            for scale, ch in channels_map.items()
        })

    def forward(self, feat, scale: str):
        if scale not in self.gates:
            return feat
        return self.gates[scale](feat)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
