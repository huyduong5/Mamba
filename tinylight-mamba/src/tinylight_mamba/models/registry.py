"""Model registry — builds YOLO26 + gate injection for training.

Injection strategy:
  Replace backbone layer[i] with BackboneGateLayer(layer, gate).
  YOLO26 fuse() only folds Conv+BN; it does not drop the gate.
  Do not replace DetectionModel.fuse — a custom method does not unpickle.

For B0: plain YOLO, no gate injection.
For B1/B2/B3/B4 (+ later hybrids): build_gate_module + inject_gate.

hybrid_h (Phase 5E, redefined): ShallowSSG(P2+P3) + LocalSSG(P3)
  + optional NeckVSS + DynamicRF before SPPF — NOT an alias of B5.
"""

from __future__ import annotations

import torch.nn as nn

from ..modules.ssg import SelectiveScanGate
from ..modules.attn_gate import AttentionGate
from ..modules.conv_gate import ConvGate

try:
    from ..modules.local_ssg import LocalSSGBlock
except ImportError:  # pragma: no cover
    LocalSSGBlock = None

try:
    from ..modules.shallow_ssg import ShallowSSGStack
except ImportError:  # pragma: no cover
    ShallowSSGStack = None

try:
    from ..modules.neck_vss import NeckVSSBlock
except ImportError:  # pragma: no cover
    NeckVSSBlock = None

try:
    from ..modules.dynamic_rf import DynamicRFPool
except ImportError:  # pragma: no cover
    DynamicRFPool = None


def _yolo_cls():
    from ultralytics import YOLO
    return YOLO


SUPPORTED_SCALES = ["p2", "p3", "p4", "p5"]

# YOLO26n channel map (must match notebook + research contract)
# Measured on yolo26n / yolo26n-p2: P3 C3k2 is 128 channels, not 64.
SCALE_CHANNELS_NANO = {"p2": 64, "p3": 128, "p4": 128, "p5": 256}
SCALE_CHANNELS_SMALL = {"p2": 64, "p3": 128, "p4": 256, "p5": 512}

SCALE_LAYER_INDEX = {"p2": 2, "p3": 4, "p4": 6, "p5": 9}

# YOLO26n: SPPF is typically near end of backbone (index ~9 on plain n;
# with P2 yaml may shift). We search by class name as fallback.
SPPF_CLASS_NAMES = ("SPPF", "C2fSPPF", "SPPFBottleneck")


class BackboneGateLayer(nn.Module):
    """Wrap a backbone layer so gate runs after it and survives fuse()."""

    def __init__(
        self,
        backbone_layer: nn.Module,
        gate_module: nn.Module,
        host: nn.Module | None = None,
    ):
        super().__init__()
        self.backbone = backbone_layer
        self.gate = gate_module
        # Ultralytics walks m.f and m.i. They must come from the YOLO layer
        # being replaced: i == -1 makes _predict_once return an embedding.
        host = host if host is not None else backbone_layer
        if not hasattr(host, "i"):
            host = gate_module if hasattr(gate_module, "i") else host
        self.f = getattr(host, "f", -1)
        self.i = getattr(host, "i", -1)
        self.type = "tinylight." + host.__class__.__name__
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.gate(self.backbone(x))


class SequentialGateStack(nn.Module):
    """Run multiple gates in series (e.g. ShallowSSG then LocalSSG at P3)."""

    def __init__(self, *gates: nn.Module):
        super().__init__()
        self.gates = nn.ModuleList(gates)

    def forward(self, x):
        for g in self.gates:
            x = g(x)
        return x


def _get_channels(scale, model_size="nano"):
    if model_size == "nano":
        return SCALE_CHANNELS_NANO.get(scale, 64)
    return SCALE_CHANNELS_SMALL.get(scale, 128)


def _find_scale_layer_index(model, scale):
    """Fixed YOLO26 backbone indices (avoids multi-element stride attrs)."""
    idx = SCALE_LAYER_INDEX.get(scale, 4)
    layers = _get_layers(model)
    n_layers = len(layers) if hasattr(layers, "__len__") else 100
    return min(idx, n_layers - 1)


def _get_layers(model):
    return model.model.model if hasattr(model.model, "model") else model.model


def resolve_yolo_checkpoint(model_cfg: dict) -> str:
    """Pick the pretrained file. ``base: yolo26s`` is the only path to YOLO26s.

    A name like ``b3_ssg`` must stay on YOLO26n. The old ``"s" in name`` rule
    loaded the small model for every SSG run.

    ``weights:`` (e.g. ``yolov8n.pt``) wins over every rule below; without it an
    unknown ``base`` would fall through to YOLO26n.
    """
    weights = model_cfg.get("weights")
    if weights:
        return str(weights)
    base = str(model_cfg.get("base") or "").strip().lower()
    if base in {"yolo26s", "yolo26s.pt", "s", "small"}:
        return "yolo26s.pt"
    if base in {"yolo26n-p2", "yolo26n-p2.yaml"}:
        return "yolo26n-p2.yaml"
    if base in {"yolo26n", "yolo26n.pt", "n", "nano"}:
        return "yolo26n.pt"
    scale = model_cfg.get("scale")
    scales = model_cfg.get("scales") or []
    name = model_cfg.get("name") or ""
    if scale == "p2" or "p2" in scales or name == "hybrid_h":
        return "yolo26n-p2.yaml"
    return "yolo26n.pt"


def pretrained_weights(model_cfg: dict) -> str | None:
    """Checkpoint whose matching layers are copied into a YAML-built model.

    ``yolo26n-p2.yaml`` otherwise starts from random init while B0 starts from
    COCO ``yolo26n.pt``, which makes the comparison meaningless.
    """
    value = model_cfg.get("pretrained")
    if value in (None, False, "", "none"):
        return None
    return str(value)


def config_expects_gate(model_cfg: dict) -> bool:
    """True when this config should leave a ``tinylight`` module in best.pt."""
    gate_module = model_cfg.get("gate_module")
    if gate_module in ("none", False):
        return False
    if gate_module:
        return True
    name = model_cfg.get("name") or ""
    return name not in ("", "b0_yolo26", None)


def layer_out_channels(layer: nn.Module) -> int:
    """Output channels of a YOLO backbone block (C3k2 / Conv / SPPF)."""
    if isinstance(layer, BackboneGateLayer):
        return layer_out_channels(layer.backbone)
    conv = getattr(layer, "conv", None)
    if conv is not None and hasattr(conv, "out_channels"):
        return int(conv.out_channels)
    cv2 = getattr(layer, "cv2", None)
    if cv2 is not None:
        inner = getattr(cv2, "conv", cv2)
        if hasattr(inner, "out_channels"):
            return int(inner.out_channels)
    c = getattr(layer, "c", None)
    if isinstance(c, int):
        return c
    raise RuntimeError(f"Cannot read out channels from {layer.__class__.__name__}")


def tinylight_state_keys(module_or_state) -> list:
    if hasattr(module_or_state, "state_dict"):
        keys = module_or_state.state_dict().keys()
    else:
        keys = module_or_state.keys()
    return [k for k in keys if "tinylight" in k]


def checkpoint_tinylight_keys(path) -> list:
    """Keys containing ``tinylight`` inside a Ultralytics best.pt."""
    import torch
    from pathlib import Path

    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = obj.get("ema") or obj.get("model") if isinstance(obj, dict) else obj
    if model is None:
        return []
    return tinylight_state_keys(model)


def _model_size_from_name(name: str) -> str:
    """Default nano (YOLO26n). Only use small channels if explicitly requested."""
    n = (name or "").lower()
    if "yolo26s" in n or n.endswith("_s") or "small" in n:
        return "small"
    return "nano"


def _find_sppf_index(model) -> int | None:
    layers = _get_layers(model)
    for i, layer in enumerate(layers):
        cname = layer.__class__.__name__
        if cname in SPPF_CLASS_NAMES or "SPPF" in cname:
            return i
    return None


def build_gate_module(model_cfg, channels=None, channels_map=None):
    """Build gate module from config dict."""
    name = model_cfg.get("name", "")
    scale = model_cfg.get("scale", "p3")
    gate_type = model_cfg.get("gate_module", None)
    scales = model_cfg.get("scales", None)
    gate_init = model_cfg.get("gate_init_value", -4.0)

    if channels is None:
        channels = _get_channels(scale, _model_size_from_name(name))

    if name in ("b3_ssg", "b4_ssg_lti") or gate_type == "ssg":
        return SelectiveScanGate(
            d_model=channels,
            d_state=model_cfg.get("d_state", 64),
            d_conv=model_cfg.get("d_conv", 4),
            expand=model_cfg.get("expand", 2),
            scan_strategy=model_cfg.get("scan_strategy", "row_major"),
            force_non_selective=model_cfg.get("force_non_selective", False),
            merge_mode=model_cfg.get("merge_mode", "conv1d"),
            gate_init_value=gate_init,
        )
    # B5 only — hybrid_h is handled separately in load_yolo_with_gate
    if name == "b5_shallow_ssg" or gate_type == "shallow_ssg":
        if ShallowSSGStack is None:
            raise ImportError("ShallowSSGStack not available")
        return ShallowSSGStack(
            channels_map=channels_map or {
                s: _get_channels(s, _model_size_from_name(name))
                for s in (scales or ["p2", "p3"])
            },
            d_state=model_cfg.get("d_state", 64),
            d_conv=model_cfg.get("d_conv", 4),
            expand=model_cfg.get("expand", 2),
            scan_strategy=model_cfg.get("scan_strategy", "row_major"),
            merge_mode=model_cfg.get("merge_mode", "conv1d"),
        )
    if name == "local_ssg" or gate_type == "local_ssg":
        if LocalSSGBlock is None:
            raise ImportError("LocalSSGBlock not available")
        return LocalSSGBlock(
            d_model=channels,
            d_state=model_cfg.get("d_state", 64),
            d_conv=model_cfg.get("d_conv", 4),
            expand=model_cfg.get("expand", 2),
            scan_strategy=model_cfg.get("scan_strategy", "row_major"),
            local_ratio=model_cfg.get("local_ratio", 0.5),
        )
    if name == "neck_vss" or gate_type == "neck_vss":
        if NeckVSSBlock is None:
            raise ImportError("NeckVSSBlock not available")
        return NeckVSSBlock(
            channels=channels,
            d_state=model_cfg.get("d_state", 64),
            d_conv=model_cfg.get("d_conv", 4),
            expand=model_cfg.get("expand", 2),
            scan_strategy=model_cfg.get("scan_strategy", "cross_scan"),
        )
    if name == "dynamic_rf" or gate_type == "dynamic_rf":
        if DynamicRFPool is None:
            raise ImportError("DynamicRFPool not available")
        return DynamicRFPool(
            channels=channels,
            kernels=tuple(model_cfg.get("kernels", [5, 9, 13])),
        )
    if gate_type == "attention" or name == "b1_attn_gate":
        ratio = model_cfg.get("attention_reduction_ratio", 8)
        return AttentionGate(channels=channels, reduction_ratio=ratio)
    if gate_type == "conv" or name == "b2_conv_gate":
        hidden = model_cfg.get("conv_channels", None)
        return ConvGate(channels=channels, hidden_channels=hidden)
    return None


def _fit_gate_channels(gate: nn.Module, channels: int) -> nn.Module:
    """Rebuild a gate when the live YOLO block width differs from the config map."""
    if isinstance(gate, SelectiveScanGate):
        if gate.d_model == channels:
            return gate
        init = float(gate.gate.g.detach().flatten()[0].item()) if hasattr(gate, "gate") else -4.0
        return SelectiveScanGate(
            d_model=channels,
            d_state=gate.d_state,
            d_conv=gate.d_conv,
            expand=gate.expand,
            scan_strategy=gate.scan_strategy,
            force_non_selective=gate.force_non_selective,
            merge_mode=gate.merge_mode,
            gate_init_value=init,
        )
    if LocalSSGBlock is not None and isinstance(gate, LocalSSGBlock):
        if gate.d_model == channels:
            return gate
        return LocalSSGBlock(
            d_model=channels,
            d_state=gate.ssg.d_state,
            d_conv=gate.ssg.d_conv,
            expand=gate.ssg.expand,
            scan_strategy=gate.ssg.scan_strategy,
            local_ratio=gate.local_ratio if hasattr(gate, "local_ratio") else 0.5,
            merge_mode=gate.ssg.merge_mode,
        )
    if NeckVSSBlock is not None and isinstance(gate, NeckVSSBlock):
        if gate.ssg.d_model == channels:
            return gate
        return NeckVSSBlock(
            channels=channels,
            d_state=gate.ssg.d_state,
            d_conv=gate.ssg.d_conv,
            expand=gate.ssg.expand,
            scan_strategy=gate.ssg.scan_strategy,
        )
    if DynamicRFPool is not None and isinstance(gate, DynamicRFPool):
        if gate.channels == channels:
            return gate
        kernels = tuple(int(p.kernel_size[0]) for p in gate.pools)
        return DynamicRFPool(channels=channels, kernels=kernels)
    return gate


def block_fuse_detection(det_model: nn.Module) -> None:
    """No-op. YOLO26 fuse() folds Conv+BN only and does not drop gates.

    Replacing ``fuse`` on the instance makes ``best.pt`` unpicklable.
    """
    return None


def inject_gate(model, gate_module, scale, scales=None):
    """Inject gate via BackboneGateLayer wrap + block fuse (notebook parity).

    Returns:
        (model, None, gate_key) — hook is unused (kept for API compat).
    """
    if scales and ShallowSSGStack is not None and isinstance(gate_module, ShallowSSGStack):
        return _inject_multi_scale(model, gate_module, scales)

    layer_idx = _find_scale_layer_index(model, scale)
    layers = _get_layers(model)
    original = layers[layer_idx]
    try:
        gate_module = _fit_gate_channels(gate_module, layer_out_channels(original))
    except RuntimeError:
        pass
    gate_key = f"tinylight_gate_{scale}"
    model.model.add_module(gate_key, gate_module)
    gate_ref = getattr(model.model, gate_key)
    layers[layer_idx] = BackboneGateLayer(original, gate_ref)
    return model, None, gate_key


def _inject_multi_scale(model, shallow_stack, scales):
    """Inject per-scale gates from a ShallowSSGStack."""
    gate_keys = []
    for scale in scales:
        if scale not in shallow_stack.gates:
            continue
        layer_idx = _find_scale_layer_index(model, scale)
        layers = _get_layers(model)
        gate = shallow_stack.gates[scale]
        try:
            gate = _fit_gate_channels(gate, layer_out_channels(layers[layer_idx]))
        except RuntimeError:
            pass
        shallow_stack.gates[scale] = gate
        gate_key = f"tinylight_gate_{scale}"
        model.model.add_module(gate_key, gate)
        layers[layer_idx] = BackboneGateLayer(layers[layer_idx], gate)
        gate_keys.append(gate_key)
    return model, None, ",".join(gate_keys)


def inject_hybrid_h(model, model_cfg):
    """TinyLight-Mamba-H stack (≠ B5):

    1. ShallowSSG on P2+P3
    2. LocalSSG stacked at P3 (after shallow)
    3. Optional NeckVSS on configured neck_scale (default p4)
    4. Optional DynamicRF wrapping SPPF (before spatial pyramid)
    """
    if ShallowSSGStack is None or LocalSSGBlock is None:
        raise ImportError("hybrid_h requires ShallowSSGStack and LocalSSGBlock")

    size = _model_size_from_name(model_cfg.get("name", "hybrid_h"))
    scales = model_cfg.get("scales") or ["p2", "p3"]
    d_state = model_cfg.get("d_state", 64)
    d_conv = model_cfg.get("d_conv", 4)
    expand = model_cfg.get("expand", 2)
    scan = model_cfg.get("scan_strategy", "cross_scan")
    merge = model_cfg.get("merge_mode", "conv1d")

    shallow = ShallowSSGStack(
        channels_map={s: _get_channels(s, size) for s in scales},
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        scan_strategy=scan,
        merge_mode=merge,
    )
    model, _, keys = _inject_multi_scale(model, shallow, scales)
    key_list = keys.split(",") if keys else []

    # Stack LocalSSG after Shallow at P3
    local_scale = model_cfg.get("local_scale", "p3")
    ch = _get_channels(local_scale, size)
    local = LocalSSGBlock(
        d_model=ch,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        scan_strategy=scan,
        local_ratio=model_cfg.get("local_ratio", 0.5),
    )
    local_key = f"tinylight_local_{local_scale}"
    model.model.add_module(local_key, local)
    layer_idx = _find_scale_layer_index(model, local_scale)
    layers = _get_layers(model)
    # layers[idx] is already BackboneGateLayer(orig, shallow); wrap further
    layers[layer_idx] = BackboneGateLayer(layers[layer_idx], local)
    key_list.append(local_key)

    use_neck = model_cfg.get("use_neck_vss", True)
    if use_neck and NeckVSSBlock is not None:
        neck_scale = model_cfg.get("neck_scale", "p4")
        neck_ch = _get_channels(neck_scale, size)
        neck = NeckVSSBlock(
            channels=neck_ch,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_strategy=model_cfg.get("neck_scan", "cross_scan"),
        )
        neck_key = f"tinylight_neck_{neck_scale}"
        model.model.add_module(neck_key, neck)
        n_idx = _find_scale_layer_index(model, neck_scale)
        layers = _get_layers(model)
        layers[n_idx] = BackboneGateLayer(layers[n_idx], neck)
        key_list.append(neck_key)

    use_drf = model_cfg.get("use_dynamic_rf", True)
    if use_drf and DynamicRFPool is not None:
        sppf_idx = _find_sppf_index(model)
        if sppf_idx is not None:
            layers = _get_layers(model)
            # Infer channels from SPPF module if possible
            sppf = layers[sppf_idx]
            drf_ch = getattr(sppf, "c", None) or _get_channels("p5", size)
            # Some SPPF use cv1 out channels
            if hasattr(sppf, "cv1") and hasattr(sppf.cv1, "conv"):
                drf_ch = sppf.cv1.conv.in_channels
            elif hasattr(sppf, "cv1") and hasattr(sppf.cv1, "in_channels"):
                drf_ch = sppf.cv1.in_channels
            drf = DynamicRFPool(
                channels=int(drf_ch),
                kernels=tuple(model_cfg.get("kernels", [5, 9, 13])),
            )
            drf_key = "tinylight_dynamic_rf"
            model.model.add_module(drf_key, drf)
            # BackboneGateLayer: gate(backbone(x)) → SPPF(DynamicRF(x))
            layers[sppf_idx] = BackboneGateLayer(
                getattr(model.model, drf_key), sppf, host=sppf
            )
            key_list.append(drf_key)

    return model, None, ",".join(key_list)


def _inject_dynamic_rf(model, model_cfg):
    """Wrap SPPF with DynamicRF (LGHVSS GMSPPF placement)."""
    if DynamicRFPool is None:
        raise ImportError("DynamicRFPool not available")
    sppf_idx = _find_sppf_index(model)
    if sppf_idx is None:
        raise RuntimeError("SPPF layer not found; cannot attach DynamicRF")
    layers = _get_layers(model)
    sppf = layers[sppf_idx]
    if hasattr(sppf, "cv1") and hasattr(sppf.cv1, "conv"):
        drf_ch = sppf.cv1.conv.in_channels
    elif hasattr(sppf, "cv1") and hasattr(sppf.cv1, "in_channels"):
        drf_ch = sppf.cv1.in_channels
    else:
        drf_ch = _get_channels("p5", _model_size_from_name(model_cfg.get("name", "")))
    drf = DynamicRFPool(
        channels=int(drf_ch),
        kernels=tuple(model_cfg.get("kernels", [5, 9, 13])),
    )
    drf_key = "tinylight_dynamic_rf"
    model.model.add_module(drf_key, drf)
    layers[sppf_idx] = BackboneGateLayer(getattr(model.model, drf_key), sppf, host=sppf)
    return model, None, drf_key


def load_yolo_with_gate(config_path_or_cfg, weights=None, scale_override=None):
    """Load YOLO (optionally from weights) and inject gate from config.

    Used by train and evaluate for consistent architecture.
    """
    if isinstance(config_path_or_cfg, dict):
        model_cfg = config_path_or_cfg
    else:
        import yaml
        from pathlib import Path
        path = Path(config_path_or_cfg)
        with open(path) as f:
            full = yaml.safe_load(f) or {}
        model_cfg = full.get("model", full)

    if scale_override:
        model_cfg = dict(model_cfg)
        model_cfg["scale"] = scale_override

    YOLO = _yolo_cls()
    if weights:
        model = YOLO(weights)
    else:
        model = YOLO(resolve_yolo_checkpoint(model_cfg))

    return attach_gates(model, model_cfg)


def attach_gates(model, model_cfg):
    """Inject gates onto a YOLO wrapper or a holder whose ``.model`` is DetectionModel.

    Ultralytics ``train()`` rebuilds the detector from YAML and drops modules that
    were attached earlier. Call this again on that rebuilt module.
    """
    name = model_cfg.get("name", "b0_yolo26")
    scale = model_cfg.get("scale")
    scales = model_cfg.get("scales")

    if not config_expects_gate(model_cfg):
        return model, None, None

    if name == "hybrid_h" or model_cfg.get("gate_module") == "hybrid_h":
        return inject_hybrid_h(model, model_cfg)

    if name in ("gmsppf", "dynamic_rf") or model_cfg.get("gate_module") == "dynamic_rf":
        return _inject_dynamic_rf(model, model_cfg)

    gate = build_gate_module(model_cfg)
    if gate is None:
        return model, None, None

    if scales and ShallowSSGStack is not None and isinstance(gate, ShallowSSGStack):
        return inject_gate(model, gate, scale or scales[0], scales=scales)
    if scale is None:
        return model, gate, None
    return inject_gate(model, gate, scale)
