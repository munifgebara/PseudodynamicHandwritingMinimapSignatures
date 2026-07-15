from __future__ import annotations

import numpy as np

from minimap_ablation_helpers import render_variant_array, variant_widths
from pdhms.ml.minimap_v2_color_width_ablation import VARIANT_ORDER


def test_four_variants_have_same_size() -> None:
    shapes = {variant: render_variant_array(variant).shape for variant in VARIANT_ORDER}

    assert set(shapes.values()) == {(512, 512, 3)}


def test_fixed_and_speed_width_variants_use_expected_width_modes() -> None:
    assert set(np.unique(variant_widths("mono_fixed")).tolist()) == {4}
    assert set(np.unique(variant_widths("rgb_fixed")).tolist()) == {4}
    assert len(set(np.unique(variant_widths("mono_speed")).tolist())) > 1
    assert len(set(np.unique(variant_widths("rgb_speed_v2")).tolist())) > 1
