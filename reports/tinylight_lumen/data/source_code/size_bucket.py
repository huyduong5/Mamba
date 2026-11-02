SIZE_BUCKETS = {
    "tiny": (0, 16**2),
    "small": (16**2, 32**2),
    "medium": (32**2, 96**2),
    "large": (96**2, float("inf")),
}


def bucket_of(bbox_w: float, bbox_h: float) -> str:
    area = bbox_w * bbox_h
    for name, (lo, hi) in SIZE_BUCKETS.items():
        if lo <= area < hi:
            return name
    raise ValueError(f"area {area} not covered by any bucket")
