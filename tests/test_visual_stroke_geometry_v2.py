from __future__ import annotations

import numpy as np

from pdhms.features.visual_stroke_geometry import (
    WIDTH_HISTOGRAM_BINS,
    colored_foreground_mask,
    extract_visual_geometry_width_features,
    light_gray_pen_up_mask,
    visual_geometry_width_feature_names,
)


def synthetic_stroke_rgb() -> np.ndarray:
    image = np.full((96, 96, 3), 255, dtype=np.uint8)
    image[45:51, 10:86] = [120, 80, 160]
    image[20:22, 10:40] = [225, 225, 225]
    return image


def test_geometry_and_width_features_are_finite() -> None:
    result = extract_visual_geometry_width_features(synthetic_stroke_rgb())

    assert result.values.size == len(visual_geometry_width_feature_names())
    assert np.all(np.isfinite(result.values))
    assert result.status == "completed"


def test_width_histogram_has_8_normalized_bins() -> None:
    result = extract_visual_geometry_width_features(synthetic_stroke_rgb())
    width_hist = result.values[-WIDTH_HISTOGRAM_BINS:]

    assert width_hist.size == WIDTH_HISTOGRAM_BINS
    assert np.isclose(width_hist.sum(), 1.0)


def test_light_gray_pen_up_is_excluded_from_colored_foreground() -> None:
    image = synthetic_stroke_rgb()
    gray = light_gray_pen_up_mask(image)
    colored = colored_foreground_mask(image)

    assert gray.sum() > 0
    assert not np.any(gray & colored)
