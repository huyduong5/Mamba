"""Legacy class-name helpers for original Bosch YAML labels.

Not used by Ultralytics train (which reads data/bosch/data.yaml + YOLO txt).
For DatasetNinja / YOLO SoT mapping see class_map.DATASETNINJA_MAP.
"""

from tinylight_mamba.data.class_map import (
    BSTLD_ORIGINAL_MAP,
    ID_TO_NAME,
    normalize_bstld_original,
)

# Back-compat aliases
BSTLD_CLASS_MAPPING = BSTLD_ORIGINAL_MAP


def normalize_class(cls_name):
    return normalize_bstld_original(cls_name)


def class_id_to_name(cls_id):
    return ID_TO_NAME.get(cls_id, "unknown")
