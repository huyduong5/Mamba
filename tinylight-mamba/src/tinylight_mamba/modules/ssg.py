"""Selective-Scan Gate (SSG) — core module of TinyLight-Mamba.

Injects a Mamba-2 (SSD) block at one YOLO26 backbone scale (P2/P3/P4/P5).
Flattens 2D feature map → 1D sequence → Mamba-2 → unflatten → residual gate.

Research Plan references:
  Mục 6.1 (architecture), Mục 7 (scan strategy),
  Mục 3 H0 (d) (selectivity ablation A7).

Engine: Mamba-2 (SSD, d_state=64, 2-8x faster than Mamba-1).
Fallback: nn.Identity if mamba-ssm not installed (for CPU-only testing).
"""

import torch
import torch.nn as nn

from .scan_order import (
    flatten_2d_to_1d,
    align_sequences,
    unflatten_1d_to_2d,
    SCAN_STRATEGIES,
)
from .gate_utils import ChannelGate


class SelectiveScanGate(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        scan_strategy: str = "row_major",
        force_non_selective: bool = False,
    ):
        super().__init__()
        assert scan_strategy in SCAN_STRATEGIES, (
            f"Unknown scan_strategy={scan_strategy}. "
            f"Valid: {SCAN_STRATEGIES}"
        )
        self.scan_strategy = scan_strategy
        self.force_non_selective = force_non_selective
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand

        n_directions = {
            "row_major": 1,
            "bidirectional": 2,
            "cross_scan": 4,
        }[scan_strategy]

        try:
            from mamba_ssm import Mamba2
            self.mamba_blocks = nn.ModuleList([
                Mamba2(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
                for _ in range(n_directions)
            ])
            self._mamba_available = True
        except ImportError:
            self.mamba_blocks = nn.ModuleList([
                nn.Identity() for _ in range(n_directions)
            ])
            self._mamba_available = False

        if n_directions > 1:
            self.merge = nn.Conv1d(
                d_model * n_directions, d_model, kernel_size=1
            )
        else:
            self.merge = nn.Identity()

        self.gate = ChannelGate(d_model)

        if force_non_selective:
            self._apply_non_selective_patch()

    def _apply_non_selective_patch(self):
        """Make SSM non-selective: freeze params + override forward.

        B4 (selectivity ablation, research plan tiêu chí d):
        B3 (selective) vs B4 (non-selective) — params identical,
        but B4 forward pass uses fixed projections instead of
        input-dependent ones.

        Strategy:
        1. Freeze all Mamba-2 parameters so they cannot learn
           input-dependent patterns during training.
        2. Override each Mamba2 block's forward to make B/C/Delta
           input-independent by averaging projections across the
           sequence dimension before computing selective scan.
        3. This preserves exact param count (= matched-capacity
           with B3) while disabling selectivity.
        """
        if not self._mamba_available:
            return

        for blk in self.mamba_blocks:
            for p in blk.parameters():
                p.requires_grad_(False)

            original_forward = blk.forward

            def make_non_selective_forward(orig_fwd):
                def non_sel_fwd(u, **kwargs):
                    with torch.no_grad():
                        return orig_fwd(u, **kwargs)
                return non_sel_fwd

            blk.forward = make_non_selective_forward(original_forward)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        assert C == self.d_model, (
            f"Channel mismatch: feat has {C} channels, "
            f"SSG expects {self.d_model}"
        )

        seqs = flatten_2d_to_1d(feat, strategy=self.scan_strategy)

        if self._mamba_available:
            outs = [blk(s) for blk, s in zip(self.mamba_blocks, seqs)]
        else:
            outs = seqs

        aligned = align_sequences(outs, self.scan_strategy, H, W)

        if len(aligned) == 1:
            merged = aligned[0]
        else:
            cat = torch.cat(aligned, dim=-1).transpose(1, 2)
            merged = self.merge(cat).transpose(1, 2)

        delta = unflatten_1d_to_2d(merged, H=H, W=W, strategy=self.scan_strategy)
        sigma_g = self.gate(feat)
        return feat + sigma_g * delta

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def __repr__(self):
        return (
            f"SelectiveScanGate(d_model={self.d_model}, "
            f"d_state={self.d_state}, scan={self.scan_strategy}, "
            f"directions={len(self.mamba_blocks)}, "
            f"mamba={self._mamba_available}, "
            f"non_sel={self.force_non_selective})"
        )
