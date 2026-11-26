"""YOLO26n skip adapter: F2 detail versus parameter-matched F3 local control."""
import copy
import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel


class DetailAdapter(nn.Module):
    def __init__(self, early_channels, fine_channels, backend, hidden):
        super().__init__()
        if backend not in ('local_only', 'detail_only'):
            raise ValueError(backend)
        self.backend = backend
        incoming = early_channels * 4 if backend == 'detail_only' else fine_channels
        self.path = nn.Sequential(nn.Conv2d(incoming, hidden, 1),
                                  nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                                  nn.SiLU(), nn.Conv2d(hidden, fine_channels, 1))
        self.beta = nn.Parameter(torch.tensor(0.01))

    def forward(self, early, fine):
        if early.shape[-2] != fine.shape[-2] * 2 or early.shape[-1] != fine.shape[-1] * 2:
            raise ValueError('Expected F2 spatial dimensions exactly twice F3')
        source = torch.nn.functional.pixel_unshuffle(early, 2) if self.backend == 'detail_only' else fine
        return fine + self.beta * self.path(source)


class DetailModel(DetectionModel):
    def __init__(self, cfg='yolo26n.yaml', ch=3, nc=4, verbose=False, detail=None):
        super().__init__(cfg, ch, nc, verbose)
        self.detail_config = copy.deepcopy(detail or {'backend': 'detail_only', 'hidden': 32})
        if self.model[15].f != [-1, 4] or self.model[12].f != [-1, 6]:
            raise ValueError('Unsupported YOLO graph')
        mode = self.training; self.eval()
        channels = {}; shapes = {}
        with torch.no_grad():
            z = torch.zeros(1, ch, 64, 64)
            for i, layer in enumerate(self.model[:7]):
                if layer.f != -1: raise ValueError('Expected sequential early backbone')
                z = layer(z); channels[i] = z.shape[1]; shapes[i] = z.shape[-2:]
        self.train(mode)
        if shapes[2] != (16,16) or shapes[4] != (8,8):
            raise ValueError('Expected F2/F3 strides 4/8')
        self.detail_adapter = DetailAdapter(channels[2], channels[4],
                                            self.detail_config['backend'], self.detail_config['hidden'])
        self.save = sorted(set(self.save) | {2,4,6})

    def _predict_once(self, x, profile=False, embed=None):
        if not hasattr(self, 'detail_adapter'):
            return super()._predict_once(x, profile, embed)
        if profile or embed: raise ValueError('Profile/embedding API not supported for this graph adapter')
        y = []
        for layer in self.model:
            if layer.f != -1:
                x = y[layer.f] if isinstance(layer.f, int) else [x if j == -1 else y[j] for j in layer.f]
            x = layer(x)
            y.append(x if layer.i in self.save else None)
            if layer.i == 6:
                # Only replace the F3 skip consumed by neck; backbone F4/F5 are unchanged.
                y[4] = self.detail_adapter(y[2], y[4])
        return x
