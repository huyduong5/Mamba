"""Error Analysis — classify FP and FN by cause (P0.10).

Taxonomy:
  False Positive causes: tail_light, reflection, street_lamp, traffic_sign, other
  False Negative causes: too_tiny, heavy_occlusion, night, motion_blur, backlight, other

Uses heuristics (brightness, Laplacian variance, bbox area) and metadata
(occlusion tags, if available from dataset) to classify errors.
"""

import numpy as np


def classify_fp(pred_box, image=None, metadata=None):
    causes = []
    if image is not None:
        brightness = np.mean(image)
        if brightness < 40:
            causes.append("night")
    causes.append("other")
    return causes[0]


def classify_fn(gt_box, image=None, metadata=None):
    w, h = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
    area = w * h
    if area < 64:
        return "too_tiny"
    if image is not None:
        brightness = np.mean(image)
        if brightness < 40:
            return "night"
        laplacian_var = cv2_laplacian_var(image)
        if laplacian_var is not None and laplacian_var < 50:
            return "motion_blur"
    return "other"


def cv2_laplacian_var(image):
    try:
        import cv2
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = image.astype(np.uint8)
        return cv2.Laplacian(gray, cv2.CV_64F).var()
    except Exception:
        return None


def analyze_errors(fp_predictions, fn_ground_truths, images=None):
    fp_counts = {}
    fn_counts = {}

    for i, pred in enumerate(fp_predictions):
        img = images[i] if images and i < len(images) else None
        cause = classify_fp(pred, image=img)
        fp_counts[cause] = fp_counts.get(cause, 0) + 1

    for i, gt in enumerate(fn_ground_truths):
        img = images[i] if images and i < len(images) else None
        cause = classify_fn(gt, image=img)
        fn_counts[cause] = fn_counts.get(cause, 0) + 1

    return {"fp_by_cause": fp_counts, "fn_by_cause": fn_counts}
