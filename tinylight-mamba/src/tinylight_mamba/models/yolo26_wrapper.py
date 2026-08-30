"""YOLO26 wrapper that injects gate modules at backbone scales via forward hooks.

Supports scales: P2 (stride 4), P3 (stride 8), P4 (stride 16), P5 (stride 32).
Uses YOLO26's STAL-aware training recipe - SSG is additive on top.

Design: hooks intercept backbone layer outputs, pass through gate_module,
and replace the tensor before it enters the neck.
"""

import torch
import torch.nn as nn


class YOLO26WithGate(nn.Module):
    def __init__(self, base_model, gate_module=None, scales=None):
        super().__init__()
        self.base_model = base_model
        self.gate_module = gate_module
        self.scales = scales or []
        self._hooks = []
        self._hooked_outputs = {}
        self._gate_applied = False

        if self.scales and self.gate_module is not None:
            self._register_hooks()

    def _get_model_layers(self):
        if hasattr(self.base_model, "model") and hasattr(self.base_model.model, "model"):
            return self.base_model.model.model
        elif hasattr(self.base_model, "model"):
            return self.base_model.model
        return []

    def _find_scale_layer(self, scale_lower, layers):
        for i, layer in enumerate(layers):
            name = str(type(layer).__name__).lower()
            if hasattr(layer, "stride"):
                stride = layer.stride
                if isinstance(stride, (tuple, list)):
                    stride = stride[0]
                if scale_lower == "p2" and stride == 4:
                    return i
                elif scale_lower == "p3" and stride == 8:
                    return i
                elif scale_lower == "p4" and stride == 16:
                    return i
                elif scale_lower == "p5" and stride == 32:
                    return i
            if "detect" in name or "head" in name:
                continue
        return None

    def _register_hooks(self):
        layers = self._get_model_layers()
        if not layers:
            return

        hooks_registered = 0
        for scale in self.scales:
            self._hooked_outputs[scale] = None
            idx = self._find_scale_layer(scale, layers)
            if idx is not None and idx < len(layers):
                hook = layers[idx].register_forward_hook(
                    self._make_gate_hook(scale)
                )
                self._hooks.append(hook)
                hooks_registered += 1

        if hooks_registered == 0:
            print(f"WARNING: Could not register hooks for scales {self.scales}")

    def _make_gate_hook(self, scale):
        def hook(module, input, output):
            if not self._gate_applied and self.gate_module is not None:
                gate_out = self.gate_module(output)
                self._hooked_outputs[scale] = gate_out
                return gate_out
            return output
        return hook

    def forward(self, x, *args, **kwargs):
        return self.base_model(x, *args, **kwargs)

    def train(self, mode=True):
        super().train(mode)
        self.base_model.train(mode)
        self._gate_applied = mode
        return self

    def eval(self):
        return self.train(False)

    def parameters(self, recurse=True):
        yield from self.base_model.parameters(recurse=recurse)
        if self.gate_module is not None:
            yield from self.gate_module.parameters()

    def named_parameters(self, prefix='', recurse=True):
        yield from self.base_model.named_parameters(prefix=prefix, recurse=recurse)
        if self.gate_module is not None:
            yield from self.gate_module.named_parameters(prefix=prefix + 'gate_module.', recurse=recurse)

    def __del__(self):
        for hook in self._hooks:
            hook.remove()

    def get_gate_outputs(self):
        return dict(self._hooked_outputs)
