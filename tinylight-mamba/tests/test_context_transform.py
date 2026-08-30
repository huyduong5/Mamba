import numpy as np
import sys
sys.path.insert(0, "src")
from tinylight_mamba.data.context_transform import full_context, local_crop, context_masked


def test_full_context_passthrough():
    img = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
    boxes = [[10, 10, 30, 30]]
    result, result_boxes = full_context(img, boxes)
    assert np.array_equal(result, img)
    assert result_boxes == boxes


def test_context_masked_shape():
    img = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
    boxes = [[10, 10, 30, 30]]
    result, _ = context_masked(img, boxes, safety_margin_px=8)
    assert result.shape == img.shape
    assert result.dtype == img.dtype


def test_local_crop_shape():
    img = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
    boxes = [[10, 10, 30, 30]]
    result, _ = local_crop(img, boxes)
    assert result.shape == img.shape
