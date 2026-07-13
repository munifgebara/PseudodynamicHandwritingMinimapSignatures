from __future__ import annotations

import numpy as np

from pdhms.features.lpq_rgb import LPQ_RGB_DIMENSION, extract_lpq_rgb_features_from_array, lpq_rgb_feature_names
from pdhms.features.visual_stroke_geometry import (
    extract_visual_geometry_width_features,
    visual_geometry_width_feature_names,
)
from pdhms.ml.minimap_v2_best_ensemble import DESCRIPTOR_NAME


def test_fixed_feature_concatenation_uses_only_lpq_geometry_and_width() -> None:
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    image[20:40, 20:44] = [100, 130, 160]

    lpq = extract_lpq_rgb_features_from_array(image)
    visual = extract_visual_geometry_width_features(image).values
    combined = np.concatenate([lpq, visual])

    assert DESCRIPTOR_NAME == "lpq_rgb_visual_geometry_width"
    assert combined.size == LPQ_RGB_DIMENSION + len(visual_geometry_width_feature_names())
    assert len(lpq_rgb_feature_names()) == LPQ_RGB_DIMENSION
