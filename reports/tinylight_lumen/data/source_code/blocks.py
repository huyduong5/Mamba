"""Local/context modules for the isolated LUMEN detector."""
import torch
from torch import nn
from torch.nn import functional as F


class AxialMamba2(nn.Module):
    """Shared mixer, independent row/column sequences, forward + reverse."""
    def __init__(self, channels=64):
        super().__init__()
        if channels <= 0 or channels % 32:
            raise ValueError('Mamba hidden width must be a positive multiple of 32')
        from mamba_ssm import Mamba2  # Fail explicitly; never substitute a CNN.
        self.norm = nn.LayerNorm(channels)
        self.mixer = Mamba2(d_model=channels, d_state=16, expand=2, headdim=8, use_mem_eff_path=False)

    def _apply(self, fn):
        super()._apply(fn)
        self.norm.float()
        self.mixer.float()
        return self

    def _scan(self, x):
        x = self.norm(x)
        return (self.mixer(x.contiguous()) + self.mixer(x.flip(1).contiguous()).flip(1)) * 0.5

    def forward(self, x):
        b, c, h, w = x.shape
        dtype = x.dtype
        # Keep SSM parameters FP32; whole-model half conversion is not supported.
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = x.float().permute(0, 2, 3, 1)
            rows = self._scan(z.reshape(b*h, w, c)).reshape(b, h, w, c)
            cols = self._scan(z.transpose(1, 2).reshape(b*w, h, c))
            cols = cols.reshape(b, w, h, c).transpose(1, 2)
            return ((rows + cols) * 0.5).permute(0, 3, 1, 2).to(dtype)


class ContextAdapter(nn.Module):
    def __init__(self, fine_channels, coarse_channels, hidden=64, backend='mamba2'):
        super().__init__()
        self.local = nn.Conv2d(fine_channels, fine_channels, 3, padding=1,
                               groups=fine_channels)
        self.down = nn.Conv2d(coarse_channels, hidden, 1)
        if backend == 'mamba2':
            self.context = AxialMamba2(hidden)
        elif backend == 'cnn_control':
            self.context = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1,
                                                   groups=hidden), nn.SiLU(),
                                         nn.Conv2d(hidden, hidden, 1))
        else:
            raise ValueError(backend)
        self.up = nn.Conv2d(hidden, fine_channels, 1)
        self.gate = nn.Conv2d(3*fine_channels, fine_channels, 1)
        self.alpha = nn.Parameter(torch.tensor(0.01))
        self.beta = nn.Parameter(torch.tensor(0.01))

    def forward(self, fine, coarse):
        local = self.local(fine)
        context = self.up(self.context(self.down(coarse)))
        context = F.interpolate(context, size=fine.shape[-2:], mode='bilinear',
                                align_corners=False)
        gate = torch.sigmoid(self.gate(torch.cat(
            [local, context, (local-context).abs()], dim=1)))
        return fine + self.alpha*gate*context + self.beta*local


def tiny_nwd(pred_xywh, target_xywh, quality, scale=12.8):
    """Positive boxes only, pixel coordinates. Additional term, NOT full loss."""
    if scale <= 0:
        raise ValueError('scale must be positive')
    if pred_xywh.shape != target_xywh.shape or pred_xywh.shape[-1] != 4:
        raise ValueError('expected matching Nx4 xywh')
    if quality.shape != pred_xywh.shape[:-1]:
        raise ValueError('quality must match positive shape')
    if pred_xywh.numel() == 0:
        return pred_xywh.sum()*0
    p, t = pred_xywh.float(), target_xywh.detach().float()
    delta = p-t
    squared = delta[..., :2].square().sum(-1) + 0.25*delta[..., 2:].square().sum(-1)
    distance = (squared+1e-6).sqrt()-1e-3
    size = t[..., 2:].clamp_min(1e-6).prod(-1).sqrt()
    weights = quality.detach().float().clamp_min(0)*(16/size).clamp(0.5, 2)
    return ((1-torch.exp(-distance/scale))*weights).sum()/weights.sum().clamp_min(1e-6)
