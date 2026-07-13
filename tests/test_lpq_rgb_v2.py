from __future__ import annotations

import numpy as np

from pdhms.features.lpq_rgb import (
    LPQ_BINS,
    LPQ_RGB_DIMENSION,
    extract_lpq_rgb_features_from_array,
    hellinger_transform,
    lpq_channel_codes,
    lpq_histogram_from_codes,
    preprocess_lpq_rgb_image,
)


def synthetic_rgb() -> np.ndarray:
    image = np.full((80, 120, 3), 255, dtype=np.uint8)
    image[20:60, 30:90, 0] = 120
    image[25:55, 35:85, 1] = 80
    image[30:50, 40:80, 2] = 160
    return image


def test_lpq_channel_produces_256_bins() -> None:
    preprocessed = preprocess_lpq_rgb_image(synthetic_rgb()).image
    codes = lpq_channel_codes(preprocessed[:, :, 0])
    histogram = lpq_histogram_from_codes(codes)

    assert histogram.size == LPQ_BINS
    assert np.isclose(histogram.sum(), 1.0)


def test_lpq_rgb_produces_768_finite_features() -> None:
    features = extract_lpq_rgb_features_from_array(synthetic_rgb())

    assert features.size == LPQ_RGB_DIMENSION
    assert np.all(np.isfinite(features))
    assert not np.isnan(hellinger_transform(features)).any()


def test_foreground_crop_preserves_aspect_ratio_before_square_padding() -> None:
    result = preprocess_lpq_rgb_image(synthetic_rgb())

    assert result.image.shape == (64, 64, 3)
    assert result.content_width > result.content_height
    assert result.bbox is not None
