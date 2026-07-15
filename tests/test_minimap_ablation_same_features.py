from __future__ import annotations

import numpy as np

from minimap_ablation_helpers import render_variant_array
from pdhms.features.lpq_rgb import extract_lpq_rgb_features_from_array
from pdhms.features.visual_stroke_geometry import extract_visual_geometry_width_features
from pdhms.ml.minimap_v2_color_width_ablation import VARIANT_ORDER


def test_same_extractor_produces_812_features_for_all_variants() -> None:
    for variant in VARIANT_ORDER:
        rgb = render_variant_array(variant)
        vector = np.concatenate(
            [
                extract_lpq_rgb_features_from_array(rgb),
                extract_visual_geometry_width_features(rgb).values,
            ]
        )
        assert vector.shape == (812,), variant
        assert np.all(np.isfinite(vector))
