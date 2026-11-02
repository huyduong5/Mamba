"""Optional neck VSS/SSG enrichment (Phase 5D stretch).

Wraps a single SelectiveScanGate for use on a neck feature path.
Placement ablation only — does not redesign PAFPN topology.
"""

from __future__ import annotations

import torch.nn as nn

from .ssg import SelectiveScanGate


class NeckVSSBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        scan_strategy: str = "cross_scan",
    ):
        super().__init__()
        self.ssg = SelectiveScanGate(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_strategy=scan_strategy,
        )

    def forward(self, x):
        return self.ssg(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
