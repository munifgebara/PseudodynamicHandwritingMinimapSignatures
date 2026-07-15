from __future__ import annotations

import numpy as np

from minimap_ablation_helpers import foreground, render_variant_array
from pdhms.ml.minimap_v2_color_width_ablation import mask_iou


def test_monochrome_variants_have_equal_rgb_channels() -> None:
    for variant in ("mono_fixed", "mono_speed"):
        rgb = render_variant_array(variant)
        mask = foreground(rgb)
        assert np.array_equal(rgb[mask, 0], rgb[mask, 1])
        assert np.array_equal(rgb[mask, 1], rgb[mask, 2])


def test_rgb_fixed_changes_only_color_against_mono_fixed() -> None:
    mono = render_variant_array("mono_fixed")
    rgb = render_variant_array("rgb_fixed")

    assert mask_iou(foreground(mono), foreground(rgb)) >= 0.97
    colored_pixels = rgb[foreground(rgb)]
    channel_range = colored_pixels.max(axis=1) - colored_pixels.min(axis=1)
    assert np.any(channel_range > 5)
