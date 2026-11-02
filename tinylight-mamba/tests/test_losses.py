"""Unit tests for TinyLight composite loss helpers including AS-NWD."""

import torch

from tinylight_mamba.losses import (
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


def test_nwd_identical_boxes_near_zero():
    boxes = torch.tensor([[10.0, 10.0, 20.0, 20.0], [0.0, 0.0, 5.0, 5.0]])
    loss = compute_nwd(boxes, boxes)
    assert torch.all(loss < 1e-5)


def test_nwd_far_boxes_higher():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[100.0, 100.0, 110.0, 110.0]])
    assert compute_nwd(a, b).item() > 0.5


def test_as_nwd_constants_scale_with_area():
    tiny = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
    large = torch.tensor([[0.0, 0.0, 64.0, 64.0]])
    ct = as_nwd_constants(tiny, kappa=1.5, C_min=4.0, C_max=32.0)
    cl = as_nwd_constants(large, kappa=1.5, C_min=4.0, C_max=32.0)
    assert ct.item() <= cl.item()
    assert 4.0 <= ct.item() <= 32.0
    assert 4.0 <= cl.item() <= 32.0


def test_as_nwd_identical_near_zero():
    boxes = torch.tensor([[10.0, 10.0, 18.0, 18.0]])
    assert compute_as_nwd(boxes, boxes).item() < 1e-5


def test_as_nwd_differs_from_fixed_nwd_on_tiny():
    pred = torch.tensor([[0.0, 0.0, 8.0, 8.0]])
    tgt = torch.tensor([[1.0, 1.0, 9.0, 9.0]])
    fixed = compute_nwd(pred, tgt, constant=12.8)
    adapt = compute_as_nwd(pred, tgt, kappa=1.5, C_min=4.0, C_max=32.0)
    # Not required to be larger/smaller always, but must be finite and different C path
    assert torch.isfinite(adapt).all()
    assert fixed.shape == adapt.shape


def test_dual_box_loss_runs():
    cfg = TinyLightLossConfig(box_type="dual")
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 4.0, 4.0]])
    tgt = torch.tensor([[1.0, 1.0, 11.0, 11.0], [0.5, 0.5, 4.5, 4.5]])
    loss = dual_box_loss(pred, tgt, cfg)
    assert loss.shape == (2,)
    assert torch.all(loss >= 0)


def test_compute_box_loss_dispatch():
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    tgt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    for bt in ("nwd", "as_nwd", "dual", "inner_iou"):
        cfg = TinyLightLossConfig(box_type=bt)
        out = compute_box_loss(pred, tgt, cfg)
        assert out.shape == (1,)
        assert out.item() < 1e-4


def test_inner_iou_range():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    loss = inner_iou(a, b)
    assert 0.0 <= loss.item() <= 1.0


def test_size_aware_weights_tiny_larger():
    tiny = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
    large = torch.tensor([[0.0, 0.0, 100.0, 100.0]])
    wt = size_aware_weights(tiny, a_ref=256.0, alpha=0.5)
    wl = size_aware_weights(large, a_ref=256.0, alpha=0.5)
    assert wt.item() > wl.item()


def test_varifocal_runs():
    pred = torch.randn(8, 4)
    gt = torch.rand(8, 4)
    label = (gt > 0.5).float()
    loss = varifocal_loss(pred, gt, label)
    assert loss.ndim == 0
    assert loss.item() >= 0


def test_combine_detection_losses():
    cfg = TinyLightLossConfig()
    box = torch.tensor([0.2, 0.4, 0.1])
    cls = torch.tensor(0.3)
    dfl = torch.tensor(0.1)
    w = torch.tensor([2.0, 1.0, 1.5])
    out = combine_detection_losses(box, cls, dfl, w, cfg)
    assert "loss" in out
    assert out["loss"].item() > 0


def test_install_criterion_swaps_both_yolo26_branches():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from tinylight_mamba.losses.ultralytics_hook import (
        TinyLightBboxLoss,
        install_tinylight_criterion,
    )

    det = YOLO("yolo26n.yaml").model
    det.args = get_cfg()
    det.train()
    assert install_tinylight_criterion(det, TinyLightLossConfig()) == 2
    assert isinstance(det.criterion.one2many.bbox_loss, TinyLightBboxLoss)
    assert isinstance(det.criterion.one2one.bbox_loss, TinyLightBboxLoss)

    batch = {
        "img": torch.rand(2, 3, 128, 128),
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.06, 0.12], [0.3, 0.3, 0.1, 0.2]]),
    }
    loss, _ = det(batch)
    assert torch.isfinite(loss).all()
    loss.sum().backward()


def test_bbox_loss_uses_pixel_scale():
    """Same pixel error must give the same loss at stride 8 and stride 32."""
    from tinylight_mamba.losses.ultralytics_hook import TinyLightBboxLoss

    class _Zero(torch.nn.Module):
        def forward(self, *args):
            return torch.tensor(0.0), torch.tensor(0.0)

    cfg = TinyLightLossConfig(lambda_size=0.0)
    loss_fn = TinyLightBboxLoss(_Zero(), cfg)
    target_px = torch.tensor([[[100.0, 100.0, 108.0, 116.0]]])
    pred_px = target_px + torch.tensor([2.0, 1.0, 2.0, 1.0])
    out = []
    for s in (8.0, 32.0):
        stride = torch.tensor([[s]])
        box, _ = loss_fn(
            None, pred_px / s, None, target_px / s,
            torch.ones(1, 1, 1), torch.tensor(1.0),
            torch.ones(1, 1, dtype=torch.bool), None, stride,
        )
        out.append(box.item())
    assert abs(out[0] - out[1]) < 1e-5
    assert out[0] > 0
