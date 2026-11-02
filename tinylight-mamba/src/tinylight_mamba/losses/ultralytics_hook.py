"""Ultralytics box-loss override for L_TinyLight / AS-NWD.

Ultralytics ``train()`` rebuilds the DetectionModel and creates its criterion
lazily, so a patch applied to the model before ``train()`` is discarded. The
trainer calls :func:`install_tinylight_criterion` after ``set_model_attributes``
instead (see ``tinylight_mamba.train``).

Only the box term is replaced. The L1/DFL term and the classification term
(BCE) stay as Ultralytics computes them; VFL is not wired in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import yaml

from .tinylight_loss import (
    TinyLightLossConfig,
    compute_box_loss,
    size_aware_weights,
)


def load_loss_config(path: Optional[Union[str, Path]] = None) -> TinyLightLossConfig:
    if path is None:
        return TinyLightLossConfig()
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    loss = raw.get("loss", raw)
    return TinyLightLossConfig(
        lambda_box=float(loss.get("lambda_box", 7.5)),
        lambda_cls=float(loss.get("lambda_cls", 0.5)),
        lambda_dfl=float(loss.get("lambda_dfl", 1.5)),
        lambda_size=float(loss.get("lambda_size", 1.0)),
        lambda_ctx=float(loss.get("lambda_ctx", 0.0)),
        box_type=str(loss.get("box_type", "as_nwd")),
        a_ref=float(loss.get("a_ref", 256.0)),
        alpha=float(loss.get("alpha", 0.5)),
        nwd_c=float(loss.get("nwd_c", 12.8)),
        kappa=float(loss.get("kappa", 1.5)),
        C_min=float(loss.get("C_min", 4.0)),
        C_max=float(loss.get("C_max", 32.0)),
        beta_tiny=float(loss.get("beta_tiny", 0.8)),
        beta_other=float(loss.get("beta_other", 0.5)),
        tiny_area=float(loss.get("tiny_area", 256.0)),
        vfl_alpha=float(loss.get("vfl_alpha", 0.75)),
        vfl_gamma=float(loss.get("vfl_gamma", 2.0)),
        inner_ratio=float(loss.get("inner_ratio", 0.7)),
    )


class TinyLightBboxLoss(nn.Module):
    """Drop-in for ``ultralytics.utils.loss.BboxLoss``.

    Box term: AS-NWD (or the configured ``box_type``) on foreground anchors,
    weighted by target score and optional size weight, normalized by
    ``target_scores_sum`` like CIoU. Second term comes from the wrapped loss.
    """

    def __init__(self, base: nn.Module, cfg: TinyLightLossConfig):
        super().__init__()
        self.base = base
        self.cfg = cfg

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz,
        stride,
    ):
        _, loss_second = self.base(
            pred_dist, pred_bboxes, anchor_points, target_bboxes,
            target_scores, target_scores_sum, fg_mask, imgsz, stride,
        )
        idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[idx].sum(-1).float()
        # Boxes arrive in grid units; AS-NWD's C is defined in pixels.
        pb = (pred_bboxes * stride)[idx].float()
        tb = (target_bboxes * stride)[idx].float()
        per = compute_box_loss(pb, tb, self.cfg)
        if self.cfg.lambda_size:
            per = per * size_aware_weights(tb, a_ref=self.cfg.a_ref, alpha=self.cfg.alpha)
        loss_box = (per * weight).sum() / target_scores_sum
        return loss_box.to(loss_second.dtype), loss_second


def _criterion_parts(criterion):
    parts = [criterion]
    for name in ("one2many", "one2one"):
        sub = getattr(criterion, name, None)
        if sub is not None:
            parts.append(sub)
    return parts


def install_tinylight_criterion(det_model, cfg: TinyLightLossConfig) -> int:
    """Build ``det_model.criterion`` and swap every ``bbox_loss`` inside it.

    Call after ``det_model.args`` is set and the model is on its device.
    Returns the number of box losses replaced (YOLO26 end-to-end head: 2).
    """
    if getattr(det_model, "criterion", None) is None:
        det_model.criterion = det_model.init_criterion()
    replaced = 0
    for part in _criterion_parts(det_model.criterion):
        bbox_loss = getattr(part, "bbox_loss", None)
        if isinstance(bbox_loss, TinyLightBboxLoss):
            replaced += 1
        elif isinstance(bbox_loss, nn.Module):
            part.bbox_loss = TinyLightBboxLoss(bbox_loss, cfg)
            replaced += 1
    return replaced
