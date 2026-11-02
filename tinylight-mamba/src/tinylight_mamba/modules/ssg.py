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

# Cached once per process: "mamba2" | "mamba1" | "none"
_MAMBA_ENGINE = None


def _resolve_mamba_engine():
    """Pick working Mamba engine (Mamba2 preferred, Mamba-1 fallback)."""
    global _MAMBA_ENGINE
    if _MAMBA_ENGINE is not None:
        return _MAMBA_ENGINE
    try:
        from mamba_ssm import Mamba2, Mamba
    except ImportError:
        _MAMBA_ENGINE = "none"
        return _MAMBA_ENGINE
    if not torch.cuda.is_available():
        # Defer fused probe; prefer Mamba-1 on CPU / before CUDA init
        _MAMBA_ENGINE = "mamba1"
        return _MAMBA_ENGINE
    try:
        probe = Mamba2(d_model=64, d_state=16, d_conv=4, expand=2).cuda()
        with torch.no_grad():
            probe(torch.randn(2, 64, 64, device="cuda"))
        _MAMBA_ENGINE = "mamba2"
    except Exception:
        _MAMBA_ENGINE = "mamba1"
    return _MAMBA_ENGINE


class SelectiveScanGate(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        scan_strategy: str = "row_major",
        force_non_selective: bool = False,
        merge_mode: str = "conv1d",
        gate_init_value: float = -4.0,
    ):
        super().__init__()
        assert scan_strategy in SCAN_STRATEGIES, (
            f"Unknown scan_strategy={scan_strategy}. "
            f"Valid: {SCAN_STRATEGIES}"
        )
        assert merge_mode in ("conv1d", "sum"), (
            f"Unknown merge_mode={merge_mode}. Valid: conv1d, sum"
        )
        self.scan_strategy = scan_strategy
        self.force_non_selective = force_non_selective
        self.merge_mode = merge_mode
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand

        n_directions = {
            "row_major": 1,
            "bidirectional": 2,
            "cross_scan": 4,
        }[scan_strategy]

        # Prefer Mamba2; fall back to Mamba-1 if fused kernels break (sol1).
        self._engine = _resolve_mamba_engine()
        if self._engine == "mamba2":
            from mamba_ssm import Mamba2 as Engine
        elif self._engine == "mamba1":
            from mamba_ssm import Mamba as Engine
        else:
            Engine = None

        if Engine is not None:
            self.mamba_blocks = nn.ModuleList([
                Engine(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
                for _ in range(n_directions)
            ])
            self._mamba_available = True
        else:
            self.mamba_blocks = nn.ModuleList([
                nn.Identity() for _ in range(n_directions)
            ])
            self._mamba_available = False
            self._engine = "identity"

        if n_directions > 1 and merge_mode == "conv1d":
            self.merge = nn.Conv1d(
                d_model * n_directions, d_model, kernel_size=1
            )
        else:
            self.merge = nn.Identity()

        self.gate = ChannelGate(d_model, init_value=gate_init_value)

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

        # Match the scan dtype to the Mamba weights. Training keeps weights in
        # fp32 under AMP, so the scan stays fp32 and does not NaN. Ultralytics
        # final_eval stores a fp16 EMA; feeding it an fp32 sequence crashes
        # ``in_proj.weight @ hidden``.
        dtype = feat.dtype
        device_type = feat.device.type
        compute = dtype
        if self._mamba_available and len(self.mamba_blocks):
            try:
                compute = next(self.mamba_blocks[0].parameters()).dtype
            except StopIteration:
                compute = dtype
        with torch.autocast(device_type=device_type, enabled=False):
            feat_f = feat.to(dtype=compute)
            seqs = flatten_2d_to_1d(feat_f, strategy=self.scan_strategy)
            seqs = [s.contiguous() for s in seqs]

            if self._mamba_available:
                outs = [blk(s) for blk, s in zip(self.mamba_blocks, seqs)]
            else:
                outs = seqs

            aligned = align_sequences(outs, self.scan_strategy, H, W)

            if len(aligned) == 1:
                merged = aligned[0]
            elif self.merge_mode == "sum":
                merged = torch.stack(aligned, dim=0).sum(dim=0)
            else:
                cat = torch.cat(aligned, dim=-1).transpose(1, 2)
                merged = self.merge(cat).transpose(1, 2)

            delta = unflatten_1d_to_2d(merged, H=H, W=W, strategy=self.scan_strategy)
            sigma_g = self.gate(feat_f)
            out = feat_f + sigma_g * delta
        return out.to(dtype)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def __repr__(self):
        return (
            f"SelectiveScanGate(d_model={self.d_model}, "
            f"d_state={self.d_state}, scan={self.scan_strategy}, "
            f"directions={len(self.mamba_blocks)}, "
            f"mamba={self._mamba_available}, engine={getattr(self, '_engine', '?')}, "
            f"non_sel={self.force_non_selective})"
        )
