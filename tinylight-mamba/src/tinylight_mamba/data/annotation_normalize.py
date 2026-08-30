BSTLD_CLASS_MAPPING = {
    "Green": 1, "Red": 2, "Yellow": 3,
    "GreenLeft": 1, "GreenRight": 1, "GreenStraight": 1,
    "GreenStraightLeft": 1, "GreenStraightRight": 1,
    "RedLeft": 2, "RedRight": 2, "RedStraight": 2,
    "RedStraightLeft": 2, "off": 0,
}

ID_TO_NAME = {0: "off", 1: "green", 2: "red", 3: "yellow"}


def normalize_class(cls_name):
    return BSTLD_CLASS_MAPPING.get(cls_name, -1)


def class_id_to_name(cls_id):
    return ID_TO_NAME.get(cls_id, "unknown")
