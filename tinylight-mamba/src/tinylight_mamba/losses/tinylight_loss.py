"""L_TinyLight — composite detection loss for tiny traffic lights.

Components:
  - Box: NWD / AS-NWD (Adaptive Scale-aware NWD) and/or Inner-IoU
  - Cls: Varifocal Loss (VFL)
  - DFL: passthrough weight (Ultralytics DFL term)
  - Size-aware weighting: up-weight tiny/small boxes

AS-NWD (TinyLight improvement over Wang et al. NWD):
  C = clip(κ · sqrt(w·h), C_min, C_max) per GT box instead of fixed 12.8.
  Dual-branch: L_box = β·AS-NWD + (1-β)·InnerIoU with β higher for tiny boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class TinyLightLossConfig:
    lambda_box: float = 7.5
    lambda_cls: float = 0.5
    lambda_dfl: float = 1.5
    lambda_size: float = 1.0
    lambda_ctx: float = 0.0
    box_type: str = "as_nwd"  # nwd | as_nwd | inner_iou | ciou | dual
    a_ref: float = 16.0 ** 2  # reference area (px^2) for size weights
    alpha: float = 0.5  # size weight exponent
    nwd_c: float = 12.8  # fixed NWD constant (paper default)
    # AS-NWD
    kappa: float = 1.5  # C ≈ κ·sqrt(area); calibrated ~median Bosch width ~8.5px
    C_min: float = 4.0
    C_max: float = 32.0
    beta_tiny: float = 0.8  # AS-NWD weight when area < tiny_area
    beta_other: float = 0.5
    tiny_area: float = 256.0  # 16^2
    vfl_alpha: float = 0.75
    vfl_gamma: float = 2.0
    inner_ratio: float = 0.7


def bbox_xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """(N,4) xyxy -> (N,4) cx,cy,w,h"""
    x1, y1, x2, y2 = boxes.unbind(-1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w = (x2 - x1).clamp(min=1e-6)
    h = (y2 - y1).clamp(min=1e-6)
    return torch.stack([cx, cy, w, h], dim=-1)


def compute_nwd(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    constant: float = 12.8,
) -> torch.Tensor:
    """Normalized Wasserstein Distance loss for tiny boxes (1 - NWD).

    pred/target: (N, 4) in xyxy.
    Returns per-box loss (N,).
    """
    p = bbox_xyxy_to_xywh(pred_xyxy)
    t = bbox_xyxy_to_xywh(target_xyxy)
    center_dist = (p[:, 0] - t[:, 0]) ** 2 + (p[:, 1] - t[:, 1]) ** 2
    wh_dist = ((p[:, 2] - t[:, 2]) ** 2 + (p[:, 3] - t[:, 3]) ** 2) * 0.25
    wasserstein2 = center_dist + wh_dist
    c = constant if not torch.is_tensor(constant) else constant
    nwd = torch.exp(-torch.sqrt(wasserstein2.clamp(min=0)) / c)
    return 1.0 - nwd


def as_nwd_constants(
    target_xyxy: torch.Tensor,
    kappa: float = 1.5,
    C_min: float = 4.0,
    C_max: float = 32.0,
) -> torch.Tensor:
    """Per-GT adaptive C = clip(κ · sqrt(w·h), C_min, C_max)."""
    t = bbox_xyxy_to_xywh(target_xyxy)
    area = (t[:, 2] * t[:, 3]).clamp(min=1e-6)
    C = kappa * torch.sqrt(area)
    return C.clamp(min=C_min, max=C_max)


def compute_as_nwd(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    kappa: float = 1.5,
    C_min: float = 4.0,
    C_max: float = 32.0,
) -> torch.Tensor:
    """Adaptive Scale-aware NWD loss (1 - AS-NWD), per-box."""
    C = as_nwd_constants(target_xyxy, kappa=kappa, C_min=C_min, C_max=C_max)
    p = bbox_xyxy_to_xywh(pred_xyxy)
    t = bbox_xyxy_to_xywh(target_xyxy)
    center_dist = (p[:, 0] - t[:, 0]) ** 2 + (p[:, 1] - t[:, 1]) ** 2
    wh_dist = ((p[:, 2] - t[:, 2]) ** 2 + (p[:, 3] - t[:, 3]) ** 2) * 0.25
    wasserstein2 = center_dist + wh_dist
    nwd = torch.exp(-torch.sqrt(wasserstein2.clamp(min=0)) / C)
    return 1.0 - nwd


def dual_box_loss(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    cfg: TinyLightLossConfig,
) -> torch.Tensor:
    """β·AS-NWD + (1-β)·InnerIoU with β higher for tiny GT boxes."""
    as_loss = compute_as_nwd(
        pred_xyxy, target_xyxy,
        kappa=cfg.kappa, C_min=cfg.C_min, C_max=cfg.C_max,
    )
    inn = inner_iou(pred_xyxy, target_xyxy, ratio=cfg.inner_ratio)
    t = bbox_xyxy_to_xywh(target_xyxy)
    area = t[:, 2] * t[:, 3]
    beta = torch.where(
        area < cfg.tiny_area,
        torch.full_like(area, cfg.beta_tiny),
        torch.full_like(area, cfg.beta_other),
    )
    return beta * as_loss + (1.0 - beta) * inn


def compute_box_loss(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    cfg: TinyLightLossConfig,
) -> torch.Tensor:
    """Dispatch box loss by cfg.box_type."""
    bt = (cfg.box_type or "as_nwd").lower()
    if bt == "nwd":
        return compute_nwd(pred_xyxy, target_xyxy, constant=cfg.nwd_c)
    if bt == "as_nwd":
        return compute_as_nwd(
            pred_xyxy, target_xyxy,
            kappa=cfg.kappa, C_min=cfg.C_min, C_max=cfg.C_max,
        )
    if bt in ("dual", "as_nwd_inner"):
        return dual_box_loss(pred_xyxy, target_xyxy, cfg)
    if bt == "inner_iou":
        return inner_iou(pred_xyxy, target_xyxy, ratio=cfg.inner_ratio)
    # ciou fallback: use inner as proxy when CIoU not available here
    return inner_iou(pred_xyxy, target_xyxy, ratio=1.0)


def inner_iou(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    ratio: float = 0.7,
) -> torch.Tensor:
    """Inner-IoU: IoU on shrunk boxes (helps tiny localization).

    Returns per-box (1 - InnerIoU) loss (N,).
    """
    def _shrink(boxes, r):
        xywh = bbox_xyxy_to_xywh(boxes)
        cx, cy, w, h = xywh.unbind(-1)
        nw, nh = w * r, h * r
        x1 = cx - nw * 0.5
        y1 = cy - nh * 0.5
        x2 = cx + nw * 0.5
        y2 = cy + nh * 0.5
        return torch.stack([x1, y1, x2, y2], dim=-1)

    p = _shrink(pred_xyxy, ratio)
    t = _shrink(target_xyxy, ratio)
    inter_x1 = torch.max(p[:, 0], t[:, 0])
    inter_y1 = torch.max(p[:, 1], t[:, 1])
    inter_x2 = torch.min(p[:, 2], t[:, 2])
    inter_y2 = torch.min(p[:, 3], t[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_p = (p[:, 2] - p[:, 0]).clamp(min=0) * (p[:, 3] - p[:, 1]).clamp(min=0)
    area_t = (t[:, 2] - t[:, 0]).clamp(min=0) * (t[:, 3] - t[:, 1]).clamp(min=0)
    union = area_p + area_t - inter + 1e-6
    iou = inter / union
    return 1.0 - iou


def size_aware_weights(
    target_xyxy: torch.Tensor,
    a_ref: float = 256.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """w = (a_ref / area)^alpha — larger weight for smaller boxes."""
    wh = bbox_xyxy_to_xywh(target_xyxy)
    area = (wh[:, 2] * wh[:, 3]).clamp(min=1.0)
    return (a_ref / area).pow(alpha)


def varifocal_loss(
    pred_score: torch.Tensor,
    gt_score: torch.Tensor,
    label: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Varifocal loss (Zhang et al.).

    pred_score/gt_score/label: same shape, typically (N, C).
    """
    pred = pred_score.sigmoid() if pred_score.min() < 0 else pred_score
    weight = alpha * pred.pow(gamma) * (1 - label) + gt_score * label
    bce = F.binary_cross_entropy(pred, gt_score, reduction="none")
    return (weight * bce).sum() / max(label.sum(), 1.0)


def combine_detection_losses(
    box_loss: torch.Tensor,
    cls_loss: torch.Tensor,
    dfl_loss: Optional[torch.Tensor],
    size_weights: Optional[torch.Tensor],
    cfg: TinyLightLossConfig,
) -> dict:
    """Combine weighted terms into L_TinyLight.

    box_loss/cls_loss may be scalars or per-box tensors.
    """
    if size_weights is not None and box_loss.ndim > 0:
        box_term = (box_loss * size_weights).mean()
        size_term = size_weights.mean() * 0.0  # already folded into box
    else:
        box_term = box_loss.mean() if box_loss.ndim > 0 else box_loss
        size_term = torch.tensor(0.0, device=box_term.device)

    cls_term = cls_loss.mean() if hasattr(cls_loss, "ndim") and cls_loss.ndim > 0 else cls_loss
    dfl_term = (
        dfl_loss.mean() if dfl_loss is not None and hasattr(dfl_loss, "ndim") and dfl_loss.ndim > 0
        else (dfl_loss if dfl_loss is not None else torch.tensor(0.0, device=box_term.device))
    )

    total = (
        cfg.lambda_box * box_term
        + cfg.lambda_cls * cls_term
        + cfg.lambda_dfl * dfl_term
        + cfg.lambda_size * size_term
    )
    return {
        "loss": total,
        "box": box_term.detach(),
        "cls": cls_term.detach() if torch.is_tensor(cls_term) else cls_term,
        "dfl": dfl_term.detach() if torch.is_tensor(dfl_term) else dfl_term,
    }
