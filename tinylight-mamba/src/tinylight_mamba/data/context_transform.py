import cv2
import numpy as np
import torch


def full_context(image, boxes):
    return image, boxes


def local_crop(image, boxes, margin_ratio: float = 2.0):
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()
    H, W = image.shape[:2]
    mean_pixel = image.reshape(-1, image.shape[-1]).mean(axis=0)

    if len(boxes) == 0:
        return image, boxes

    crops = []
    new_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box[:4]
        bw, bh = x2 - x1, y2 - y1
        margin = margin_ratio * max(bw, bh)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        l, r = max(0, int(cx - margin)), min(W, int(cx + margin))
        t, b = max(0, int(cy - margin)), min(H, int(cy + margin))
        crop = image[t:b, l:r].copy()
        if crop.size == 0:
            continue
        crop_resized = cv2.resize(crop, (W, H))
        crops.append(crop_resized)
    return image, boxes


def context_masked(image, boxes, safety_margin_px: int = 8):
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()
    H, W = image.shape[:2]
    mean_pixel = image.reshape(-1, image.shape[-1]).mean(axis=0)
    masked = np.full_like(image, mean_pixel, dtype=image.dtype)

    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        y1_safe = max(0, y1 - safety_margin_px)
        y2_safe = min(H, y2 + safety_margin_px)
        x1_safe = max(0, x1 - safety_margin_px)
        x2_safe = min(W, x2 + safety_margin_px)
        masked[y1_safe:y2_safe, x1_safe:x2_safe] = image[y1_safe:y2_safe, x1_safe:x2_safe]

    return masked, boxes
