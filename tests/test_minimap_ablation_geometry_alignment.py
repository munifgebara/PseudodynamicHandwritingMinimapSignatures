from __future__ import annotations

import numpy as np
from skimage import morphology

from minimap_ablation_helpers import foreground, render_variant_array
from pdhms.ml.minimap_v2_color_width_ablation import VARIANT_ORDER, centroid_distance, mask_iou


def test_geometry_centers_are_equivalent_across_variants() -> None:
    masks = {variant: foreground(render_variant_array(variant)) for variant in VARIANT_ORDER}
    skeletons = {
        variant: morphology.skeletonize(mask.astype(bool))
        for variant, mask in masks.items()
    }

    reference = skeletons["mono_fixed"]
    for variant, skeleton in skeletons.items():
        assert centroid_distance(reference, skeleton) <= 12.0, variant
        assert mask_iou(reference, skeleton) >= 0.30, variant


def test_foreground_is_not_clipped() -> None:
    for variant in VARIANT_ORDER:
        mask = foreground(render_variant_array(variant))
        border_pixels = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
        assert not np.any(border_pixels), variant
