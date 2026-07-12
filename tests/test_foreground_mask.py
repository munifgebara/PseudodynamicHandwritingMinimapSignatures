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


def test_foreground_mask_detects_rgb_and_antialiased_lines() -> None:
    rgb = np.full((24, 24, 3), 255, dtype=np.uint8)
    rgb[4, 2:20] = [180, 255, 255]
    rgb[8, 2:20] = [255, 180, 255]
    rgb[12, 2:20] = [255, 255, 180]
    rgb[16, 2:20] = [248, 248, 248]

    mask, found = foreground_mask(rgb, ForegroundMaskConfig(threshold=250, dilation_radius=0))

    assert found
    assert mask[4, 10]
    assert mask[8, 10]
    assert mask[12, 10]
    assert mask[16, 10]
    assert not np.isnan(mask.astype(float)).any()


def test_empty_foreground_mask_uses_full_fallback() -> None:
    rgb = np.full((10, 10, 3), 255, dtype=np.uint8)

    mask, found = foreground_mask(rgb, ForegroundMaskConfig(threshold=250, minimum_pixels=2))

    assert not found
    assert mask.all()


def test_canonical_crop_preserves_output_size() -> None:
    rgb = np.full((30, 50, 3), 255, dtype=np.uint8)
    rgb[10:20, 20:30] = [50, 80, 120]

    cropped, found = canonical_crop_rgb(rgb, CanonicalCropConfig(output_size=32))

    assert found
    assert cropped.shape == (32, 32, 3)
