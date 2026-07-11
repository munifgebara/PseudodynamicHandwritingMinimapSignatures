import numpy as np

from pdhms.features.foreground_mask import (
    CanonicalCropConfig,
    ForegroundMaskConfig,
    canonical_crop_rgb,
    foreground_mask,
)


def test_foreground_mask_excludes_white_background() -> None:
    rgb = np.full((20, 20, 3), 255, dtype=np.uint8)
    rgb[8:12, 8:12] = [80, 100, 120]

    mask, found = foreground_mask(rgb, ForegroundMaskConfig(threshold=250, dilation_radius=0))

    assert found
    assert not mask[0, 0]
    assert mask[10, 10]


def test_canonical_crop_preserves_output_size() -> None:
    rgb = np.full((30, 50, 3), 255, dtype=np.uint8)
    rgb[10:20, 20:30] = [50, 80, 120]

    cropped, found = canonical_crop_rgb(rgb, CanonicalCropConfig(output_size=32))

    assert found
    assert cropped.shape == (32, 32, 3)
