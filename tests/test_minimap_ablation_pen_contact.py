from __future__ import annotations

import numpy as np
from scipy import ndimage

from minimap_ablation_helpers import render_variant_array


def test_pen_up_is_light_gray_and_dashed() -> None:
    rgb = render_variant_array("mono_fixed")
    gray = np.all(rgb == np.asarray([225, 225, 225], dtype=np.uint8), axis=2)
    labeled, count = ndimage.label(gray)

    assert count >= 2
    assert int(np.max(np.bincount(labeled.ravel())[1:])) > 0


def test_pen_down_contains_continuous_dark_foreground() -> None:
    rgb = render_variant_array("mono_fixed")
    dark = np.all(rgb < np.asarray([90, 90, 90], dtype=np.uint8), axis=2)
    labeled, count = ndimage.label(dark)
    component_sizes = np.bincount(labeled.ravel())[1:] if count else np.asarray([])

    assert count >= 1
    assert component_sizes.max(initial=0) > 20
