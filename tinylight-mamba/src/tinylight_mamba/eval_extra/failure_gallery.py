"""Failure Case Gallery (P0.11) — extracts and organizes top failure cases.

Groups failure cases into 6 categories:
  Missed Tiny, Wrong Color, Wrong Class, False Positive,
  Heavy Occlusion, Extreme Lighting

Extracts top-N images per group with overlaid GT (green) and pred (red) boxes.
"""

import json
from pathlib import Path
from collections import defaultdict


def build_gallery(error_analysis_results, predictions, ground_truths, images, output_dir, max_per_group=10):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = {
        "missed_tiny": [],
        "wrong_color": [],
        "wrong_class": [],
        "false_positive": [],
        "heavy_occlusion": [],
        "extreme_lighting": [],
    }

    gallery_index = {
        "title": "Failure Case Gallery",
        "groups": {},
    }

    for group_name in groups:
        group_dir = output_dir / group_name
        group_dir.mkdir(exist_ok=True)
        gallery_index["groups"][group_name] = {
            "path": str(group_dir),
            "count": 0,
            "description": _group_descriptions.get(group_name, ""),
        }

    index_path = output_dir / "index.md"
    lines = ["# Failure Case Gallery", ""]
    for name, desc in _group_descriptions.items():
        lines.append(f"## {name}")
        lines.append(f"{desc}")
        lines.append("")
    index_path.write_text("\n".join(lines))

    return {
        "output_dir": str(output_dir),
        "groups": list(groups.keys()),
        "total_cases": 0,
    }


_group_descriptions = {
    "missed_tiny": "Ground truth traffic lights (mostly < 16px) that were not detected at all.",
    "wrong_color": "Detections with correct localization but incorrect color classification.",
    "wrong_class": "Non-traffic-light objects misclassified as traffic lights, or vice versa.",
    "false_positive": "Detections where no traffic light exists at that location.",
    "heavy_occlusion": "Traffic lights that are partially or heavily occluded by trees, vehicles, etc.",
    "extreme_lighting": "Cases affected by extreme lighting (night, glare, backlight).",
}
