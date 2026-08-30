#!/usr/bin/env python3
import sys
from pathlib import Path
import yaml

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not installed")
    sys.exit(1)


def main():
    print("=== YOLO26 Layer Inspection ===")

    try:
        model = YOLO("yolo26n.pt")
    except Exception:
        print("YOLO26 not available, trying YOLO11")
        model = YOLO("yolo11n.pt")

    print(f"Model type: {type(model.model).__name__}")

    layers = model.model.model if hasattr(model.model, "model") else model.model

    layer_info = {}
    print(f"\nTotal layers: {len(layers)}")
    print("-" * 60)
    for i, layer in enumerate(layers):
        layer_str = str(layer)[:80]
        scale_hint = ""
        name_lower = layer_str.lower()
        if "p2" in name_lower and "detect" not in name_lower:
            scale_hint = "  <-- P2 candidate"
        elif "p3" in name_lower and "detect" not in name_lower:
            scale_hint = "  <-- P3 candidate"
        elif "p4" in name_lower and "detect" not in name_lower:
            scale_hint = "  <-- P4 candidate"
        elif "p5" in name_lower and "detect" not in name_lower:
            scale_hint = "  <-- P5 candidate"

        print(f"  [{i:3d}] {layer_str}{scale_hint}")
        layer_info[f"layer_{i}"] = {
            "index": i,
            "type": type(layer).__name__,
            "repr": layer_str,
            "scale_hint": scale_hint.strip() if scale_hint else None,
        }

    output_path = Path("configs/_yolo26_layer_map.yaml")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.dump(layer_info, default_flow_style=False))
    print(f"\nLayer map saved to {output_path}")


if __name__ == "__main__":
    main()
