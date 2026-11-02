"""TinyLight composite losses for tiny traffic-light detection."""

from .tinylight_loss import (
    TinyLightLossConfig,
    compute_nwd,
    compute_as_nwd,
    as_nwd_constants,
    compute_box_loss,
    dual_box_loss,
    inner_iou,
    size_aware_weights,
    varifocal_loss,
    combine_detection_losses,
)

__all__ = [
    "TinyLightLossConfig",
    "compute_nwd",
    "compute_as_nwd",
    "as_nwd_constants",
    "compute_box_loss",
    "dual_box_loss",
    "inner_iou",
    "size_aware_weights",
    "varifocal_loss",
    "combine_detection_losses",
]
