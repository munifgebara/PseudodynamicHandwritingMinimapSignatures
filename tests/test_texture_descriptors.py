import numpy as np

from pdhms.features.texture_descriptors import (
    extract_descriptor_block,
    normalize_histogram,
)


def synthetic_rgb() -> np.ndarray:
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    image[16:48, 12:18, 0] = 120
    image[20:26, 10:52, 1] = 90
    image[34:44, 20:50, 2] = 150
    return image


def test_texture_descriptors_are_finite() -> None:
    image = synthetic_rgb()
    for descriptor in (
        "grayscale_lbp",
        "rgb_lbp",
        "rgb_multiscale_lbp",
        "opponent_lbp",
        "semantic_color_statistics",
    ):
        result = extract_descriptor_block(image, descriptor)
        assert result.status == "completed"
        assert result.values.size > 0
        assert np.all(np.isfinite(result.values))


def test_histogram_is_normalized() -> None:
    hist = normalize_histogram(np.array([0, 1, 1, 2], dtype=float), bins=3, value_range=(0, 3))

    assert np.isclose(hist.sum(), 1.0)
    assert np.all(np.isfinite(hist))
