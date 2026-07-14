from __future__ import annotations

import numpy as np
from PIL import Image

from pdhms.ml.minimap_v2_resnet18 import SafeRandomCanvasTranslation


def test_safe_canvas_translation_integer_bounded_shift() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[200:260, 210:270] = [10, 20, 30]
    result = SafeRandomCanvasTranslation(probability=1.0)(Image.fromarray(array, mode="RGB"), seed=7)

    assert isinstance(result.audit["dx"], int)
    assert isinstance(result.audit["dy"], int)
    assert abs(int(result.audit["dx"])) <= 16
    assert abs(int(result.audit["dy"])) <= 16
    assert result.image.size == (512, 512)


def test_probability_zero_produces_identity() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[30:60, 30:60] = [0, 100, 200]
    image = Image.fromarray(array, mode="RGB")
    result = SafeRandomCanvasTranslation(probability=0.0)(image, seed=123)

    assert result.audit["applied"] is False
    assert result.audit["dx"] == 0
    assert result.audit["dy"] == 0
    assert np.array_equal(np.asarray(result.image), array)


def test_probability_one_attempts_translation() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[180:220, 180:220] = [0, 0, 0]
    result = SafeRandomCanvasTranslation(probability=1.0)(Image.fromarray(array, mode="RGB"), seed=5)

    assert result.audit["applied"] is True
