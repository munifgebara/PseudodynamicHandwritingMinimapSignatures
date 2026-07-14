from __future__ import annotations

import numpy as np
from PIL import Image

from pdhms.ml.minimap_v2_resnet18 import SafeRandomCanvasTranslation, safe_translation_seed


def test_same_seed_produces_same_shift_and_pixels() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[180:230, 190:240] = [0, 50, 100]
    image = Image.fromarray(array, mode="RGB")
    transform = SafeRandomCanvasTranslation(probability=1.0)

    first = transform(image, seed=123)
    second = transform(image, seed=123)

    assert first.audit["dx"] == second.audit["dx"]
    assert first.audit["dy"] == second.audit["dy"]
    assert np.array_equal(np.asarray(first.image), np.asarray(second.image))


def test_different_seed_can_produce_different_shift() -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[180:230, 190:240] = [0, 50, 100]
    image = Image.fromarray(array, mode="RGB")
    transform = SafeRandomCanvasTranslation(probability=1.0)
    base = transform(image, seed=1).audit

    assert any(
        (other := transform(image, seed=seed).audit)["dx"] != base["dx"] or other["dy"] != base["dy"]
        for seed in range(2, 30)
    )


def test_seed_formula_uses_subject_epoch_and_access_counter() -> None:
    seed_a = safe_translation_seed(
        base_seed=42,
        repeat=1,
        outer_fold=1,
        inner_fold=1,
        task_id=1,
        epoch=1,
        subject_id="00001",
        sample_access_counter=1,
    )
    seed_b = safe_translation_seed(
        base_seed=42,
        repeat=1,
        outer_fold=1,
        inner_fold=1,
        task_id=1,
        epoch=2,
        subject_id="00001",
        sample_access_counter=1,
    )
    assert seed_a != seed_b
