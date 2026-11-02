"""Single source of truth for TinyLight dataset class IDs.

Bosch / DatasetNinja (production Ultralytics train): YOLO_NAMES / DATASETNINJA_MAP.
LISA Roboflow SoT: LISA_YOLO_NAMES (nc=3).
S2TLD SoT: S2TLD_YOLO_NAMES (nc=4 + wait_on→yellow).
Harmonize maps fold external datasets into Bosch-4 for A6 cross-domain eval.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional

# ---------------------------------------------------------------------------
# Bosch — locked SoT (do not reorder after P0.6 checkpoints on sol1)
# ---------------------------------------------------------------------------
YOLO_NAMES: List[str] = ["off", "green", "red", "yellow"]
BOSCH_YOLO_NAMES = YOLO_NAMES

DATASETNINJA_MAP: Dict[str, int] = {
    "off": 0,
    "green": 1,
    "red": 2,
    "yellow": 3,
}

ID_TO_NAME: Dict[int, str] = {i: n for i, n in enumerate(YOLO_NAMES)}

BSTLD_ORIGINAL_MAP: Dict[str, int] = {
    "Green": 1,
    "Red": 2,
    "Yellow": 3,
    "GreenLeft": 1,
    "GreenRight": 1,
    "GreenStraight": 1,
    "GreenStraightLeft": 1,
    "GreenStraightRight": 1,
    "RedLeft": 2,
    "RedRight": 2,
    "RedStraight": 2,
    "RedStraightLeft": 2,
    "off": 0,
    "Off": 0,
}

# ---------------------------------------------------------------------------
# LISA Roboflow YOLO (locked nc=3 — matches uploaded Universe export)
# ---------------------------------------------------------------------------
LISA_YOLO_NAMES: List[str] = ["go", "stop", "warning"]
LISA_YOLO_MAP: Dict[str, int] = {n: i for i, n in enumerate(LISA_YOLO_NAMES)}

# Legacy CSV prepare_lisa directional variants → Roboflow-3 (go/stop/warning)
LISA_CSV_TO_ROBOFLOW: Dict[str, int] = {
    "go": 0,
    "goForward": 0,
    "goLeft": 0,
    "stop": 1,
    "stopLeft": 1,
    "warning": 2,
    "warningLeft": 2,
}

# ---------------------------------------------------------------------------
# S2TLD (VOC) — map to Bosch-aligned 0..3; wait_on → yellow
# ---------------------------------------------------------------------------
S2TLD_YOLO_NAMES: List[str] = ["off", "green", "red", "yellow"]
S2TLD_YOLO_MAP: Dict[str, int] = {
    "off": 0,
    "green": 1,
    "red": 2,
    "yellow": 3,
    "wait_on": 3,  # waiting/amber-like; fold into yellow for YOLO-4
    "wait": 3,
}

# ---------------------------------------------------------------------------
# A6 harmonize → Bosch-4 (or -1 if drop)
# ---------------------------------------------------------------------------
# LISA go/stop/warning → green/red/yellow (no off)
LISA_TO_BOSCH: Dict[int, int] = {
    0: 1,  # go → green
    1: 2,  # stop → red
    2: 3,  # warning → yellow
}

# S2TLD already Bosch-aligned ids
S2TLD_TO_BOSCH: Dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3}


def yolo_names_dict() -> Dict[int, str]:
    return dict(ID_TO_NAME)


def normalize_datasetninja(class_title: str) -> int:
    return DATASETNINJA_MAP.get(class_title, -1)


def normalize_bstld_original(cls_name: str) -> int:
    return BSTLD_ORIGINAL_MAP.get(cls_name, -1)


def normalize_s2tld(name: str) -> int:
    return S2TLD_YOLO_MAP.get(name.strip().lower(), -1)


def harmonize_to_bosch(dataset: str, class_id: int) -> int:
    """Map external dataset class id → Bosch-4 id, or -1 to drop."""
    ds = dataset.lower()
    if ds in ("bosch", "bstld"):
        return class_id if class_id in ID_TO_NAME else -1
    if ds == "lisa":
        return LISA_TO_BOSCH.get(class_id, -1)
    if ds in ("s2tld", "s²tld"):
        return S2TLD_TO_BOSCH.get(class_id, -1)
    return -1


def _coerce_name(value) -> str:
    if value is False:
        return "off"
    if value is True:
        return "on"
    return str(value)


def assert_yolo_contract(names: Mapping, expected: Optional[Mapping] = None) -> None:
    """Raise if names do not match expected SoT (default Bosch)."""
    expected = dict(expected) if expected is not None else yolo_names_dict()
    expected = {int(k): _coerce_name(v) for k, v in expected.items()}
    normalized = {int(k): _coerce_name(v) for k, v in names.items()}
    if normalized != expected:
        raise ValueError(f"YOLO names mismatch: got {normalized}, expected {expected}")


def names_list_to_dict(names: List[str]) -> Dict[int, str]:
    return {i: n for i, n in enumerate(names)}
