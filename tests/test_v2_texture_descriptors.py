from __future__ import annotations

import numpy as np

from pdhms.features.minimap_v2_texture_descriptors import (
    DESCRIPTOR_BLOCKS,
    extract_descriptor_block,
    extract_descriptor_set,
    foreground_mask,
)


def synthetic_v2_minimap() -> np.ndarray:
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    image[10:50, 12:18, 0] = 180
    image[10:50, 12:18, 1] = 90
    image[10:50, 12:18, 2] = 140
    image[30:38, 18:54, 0] = 80
    image[30:38, 18:54, 1] = 160
    image[30:38, 18:54, 2] = 70
    return image


def test_all_v2_descriptor_blocks_are_finite() -> None:
    image = synthetic_v2_minimap()

    for block in DESCRIPTOR_BLOCKS:
        values = extract_descriptor_block(image, block.name)
        assert values.size > 0
        assert np.all(np.isfinite(values))


def test_v2_descriptor_set_is_finite() -> None:
    values = extract_descriptor_set(synthetic_v2_minimap(), "C10_compact_complete")

    assert values.size > 0
    assert np.all(np.isfinite(values))


def test_foreground_mask_uses_rendered_minimap_pixels() -> None:
    mask = foreground_mask(synthetic_v2_minimap())

    assert mask.any()
    assert not mask[0, 0]
