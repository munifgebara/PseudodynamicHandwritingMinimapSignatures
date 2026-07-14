"""Foreground attribution metric tests."""

import numpy as np
from PIL import Image

from pdhms.xai.faithfulness import foreground_attribution_metrics, visual_foreground_masks


def test_foreground_and_pen_up_are_png_only() -> None:
    array = np.full((16, 16, 3), 255, dtype=np.uint8)
    array[2:5, 2:5] = [10, 20, 30]
    array[8:10, 8:10] = [225, 225, 225]
    image = Image.fromarray(array, mode="RGB")

    masks = visual_foreground_masks(image, size=(16, 16))

    assert masks["foreground"].sum() == 13
    assert masks["colored_stroke"].sum() == 9
    assert masks["pen_up"].sum() == 4


def test_foreground_attribution_ratios_are_finite() -> None:
    array = np.full((16, 16, 3), 255, dtype=np.uint8)
    array[2:5, 2:5] = [10, 20, 30]
    image = Image.fromarray(array, mode="RGB")
    importance = np.zeros((16, 16), dtype=np.float32)
    importance[2:5, 2:5] = 1.0

    metrics = foreground_attribution_metrics(importance, image)

    assert metrics["foreground_attribution_ratio"] == 1.0
    assert metrics["background_attribution_ratio"] == 0.0
    assert metrics["background_warning"] is False

