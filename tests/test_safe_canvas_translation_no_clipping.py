from __future__ import annotations

import numpy as np
from PIL import Image

from pdhms.ml.minimap_v2_resnet18 import SafeRandomCanvasTranslation


def test_translation_preserves_foreground_count_and_forbids_clipping() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[0:30, 0:40] = [15, 25, 35]
    image = Image.fromarray(array, mode="RGB")

    result = SafeRandomCanvasTranslation(probability=1.0)(image, seed=11)

    assert result.audit["foreground_pixels_before"] == result.audit["foreground_pixels_after"]
    assert result.audit["clipping_detected"] is False
    assert result.audit["dx"] >= 0
    assert result.audit["dy"] >= 0


def test_no_nonwhite_pixel_is_discarded() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[100:110, 100:115] = [10, 20, 30]
    array[120:124, 130:135] = [225, 225, 225]
    result = SafeRandomCanvasTranslation(probability=1.0)(Image.fromarray(array, mode="RGB"), seed=21)

    before = np.asarray(array)
    after = np.asarray(result.image)
    before_nonwhite = before[np.any(before < 250, axis=2)]
    after_nonwhite = after[np.any(after < 250, axis=2)]
    assert sorted(map(tuple, before_nonwhite.tolist())) == sorted(map(tuple, after_nonwhite.tolist()))
