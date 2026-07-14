from __future__ import annotations

import numpy as np
from PIL import Image

from pdhms.ml.minimap_v2_resnet18 import SafeRandomCanvasTranslation, translate_canvas_integer


def test_rgb_values_and_stroke_pixels_are_preserved_without_interpolation() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[200:204, 210:214] = [7, 80, 160]
    array[220:224, 230:234] = [225, 225, 225]

    translated = translate_canvas_integer(array, dx=16, dy=-12)

    before_values = array[np.any(array < 250, axis=2)]
    after_values = translated[np.any(translated < 250, axis=2)]
    assert sorted(map(tuple, before_values.tolist())) == sorted(map(tuple, after_values.tolist()))
    assert set(map(tuple, translated.reshape(-1, 3).tolist())).issubset(set(map(tuple, array.reshape(-1, 3).tolist())))


def test_new_background_is_white() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[100:140, 100:140] = [0, 0, 0]
    translated = translate_canvas_integer(array, dx=16, dy=16)

    assert np.all(translated[:16, :, :] == 255)
    assert np.all(translated[:, :16, :] == 255)


def test_safe_translation_preserves_pen_up_gray_pixels() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[50:55, 60:80] = [225, 225, 225]
    result = SafeRandomCanvasTranslation(probability=1.0)(Image.fromarray(array, mode="RGB"), seed=31)

    after = np.asarray(result.image)
    assert int(np.sum(np.all(after == [225, 225, 225], axis=2))) == 100
