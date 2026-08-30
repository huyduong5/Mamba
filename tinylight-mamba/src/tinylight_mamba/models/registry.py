"""Model registry — builds YOLO26 + gate injection for training.

For B0: plain YOLO, no gate injection.
For B1/B2/B3/B4: loads YOLO, builds gate, injects via forward hook
on the backbone output layer, and adds gate as model submodule
so optimizer sees its parameters.
"""

import torch.nn as nn
from ultralytics import YOLO

from ..modules.ssg import SelectiveScanGate
from ..modules.attn_gate import AttentionGate
from ..modules.conv_gate import ConvGate


SUPPORTED_SCALES = ["p2", "p3", "p4", "p5"]

SCALE_CHANNELS_NANO = {"p2": 64, "p3": 64, "p4": 128, "p5": 256}
SCALE_CHANNELS_SMALL = {"p2": 64, "p3": 128, "p4": 256, "p5": 512}


def _get_channels(scale, model_size="nano"):
    if model_size == "nano":
        return SCALE_CHANNELS_NANO.get(scale, 64)
    else:
        return SCALE_CHANNELS_SMALL.get(scale, 128)


def _find_scale_layer_index(model, scale):
    """Find backbone output layer index for given scale.

    YOLO26 standard layer indices (nano/small/medium):
      P2 (stride 4):  layer[2]
      P3 (stride 8):  layer[4]
      P4 (stride 16): layer[6]
      P5 (stride 32): layer[9]

    Using fixed indices avoids RuntimeError from multi-element
    tensor stride attributes in Ultralytics YOLO26.
    """
    scale_indices = {"p2": 2, "p3": 4, "p4": 6, "p5": 9}
    idx = scale_indices.get(scale, 4)

    layers = model.model.model if hasattr(model.model, "model") else model.model
    n_layers = len(layers) if hasattr(layers, "__len__") else 100
    return min(idx, n_layers - 1)


def build_gate_module(model_cfg):
    """Build gate module from config dict."""
    name = model_cfg.get("name", "")
    scale = model_cfg.get("scale", "p3")
    gate_type = model_cfg.get("gate_module", None)

    channels = _get_channels(scale,
                             "nano" if "n" in name else "small")

    if name in ("b3_ssg", "b4_ssg_lti"):
        return SelectiveScanGate(
            d_model=channels,
            d_state=model_cfg.get("d_state", 64),
            d_conv=model_cfg.get("d_conv", 4),
            expand=model_cfg.get("expand", 2),
            scan_strategy=model_cfg.get("scan_strategy", "row_major"),
            force_non_selective=model_cfg.get("force_non_selective", False),
        )
    elif gate_type == "attention":
        ratio = model_cfg.get("attention_reduction_ratio", 8)
        return AttentionGate(channels=channels, reduction_ratio=ratio)
    elif gate_type == "conv":
        hidden = model_cfg.get("conv_channels", None)
        return ConvGate(channels=channels, hidden_channels=hidden)
    return None


def inject_gate(model, gate_module, scale):
    """Inject gate module into loaded YOLO model.

    Strategy:
    1. Add gate as a named submodule of model.model so optimizer sees params
    2. Register forward hook on the backbone output layer at target scale
    3. The hook passes backbone features through gate, returns gated features

    This preserves Ultralytics training loop compatibility while
    injecting the gate in the correct position (before neck).
    """
    gate_key = f"tinylight_gate_{scale}"
    model.model.add_module(gate_key, gate_module)

    layer_idx = _find_scale_layer_index(model, scale)
    layers = model.model.model if hasattr(model.model, "model") else model.model

    gate_ref = getattr(model.model, gate_key)

    def make_gate_hook(gate):
        def hook(module, input, output):
            return gate(output)
        return hook

    hook = layers[layer_idx].register_forward_hook(make_gate_hook(gate_ref))

    return model, hook, gate_key
