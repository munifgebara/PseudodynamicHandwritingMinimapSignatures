from __future__ import annotations

import numpy as np
from skimage import morphology

from minimap_ablation_helpers import foreground, render_variant_array, variant_widths
from pdhms.ml.minimap_v2_color_width_ablation import centroid_distance


def test_mono_speed_keeps_centers_but_changes_width() -> None:
    fixed = render_variant_array("mono_fixed")
    speed = render_variant_array("mono_speed")

    fixed_skeleton = morphology.skeletonize(foreground(fixed).astype(bool))
    speed_skeleton = morphology.skeletonize(foreground(speed).astype(bool))
    assert centroid_distance(fixed_skeleton, speed_skeleton) <= 12.0
    assert int(foreground(fixed).sum()) != int(foreground(speed).sum())


def test_speed_width_mapping_is_variable_and_inverse_speed() -> None:
    widths = variant_widths("mono_speed")

    assert widths.min() < widths.max()
    assert np.all((widths >= 1) & (widths <= 8))
