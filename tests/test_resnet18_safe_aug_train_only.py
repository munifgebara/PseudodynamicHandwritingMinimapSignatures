from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from pdhms.ml.minimap_v2_resnet18 import (
    ResNet18Config,
    deterministic_transform,
    training_epoch_tensors,
    transform_specification,
)


def test_training_epoch_uses_safe_augmentation(tmp_path: Path) -> None:
    array = np.full((512, 512, 3), 255, dtype=np.uint8)
    array[200:260, 200:260] = [0, 120, 200]
    image_path = tmp_path / "subject_00001_task_1_v2.png"
    Image.fromarray(array, mode="RGB").save(image_path)
    with Image.open(image_path) as image:
        deterministic = deterministic_transform(image).unsqueeze(0)
    rows = pd.DataFrame(
        [{"image_path": str(image_path), "subject_id": "00001", "task_id": 1, "label": "PD"}]
    )
    config = ResNet18Config(
        minimaps_root=tmp_path,
        metadata=tmp_path / "metadata.xlsx",
        splits=tmp_path / "splits.json",
        output_root=tmp_path,
        no_augmentation=False,
        augmentation="safe-translation",
        translation_probability=0.80,
        max_shift_pixels=16,
    )

    augmented = training_epoch_tensors(
        deterministic,
        train_rows=rows,
        config=config,
        context={"repeat": 1, "outer_fold": 1, "inner_fold": 1, "task_id": 1},
        epoch=1,
        audit_recorder=None,
    )

    assert tuple(augmented.shape) == (1, 3, 224, 224)
    assert torch.isfinite(augmented).all()


def test_validation_and_test_preprocessing_remains_deterministic() -> None:
    spec = transform_specification()
    assert spec["no_augmentation"] is True
    assert spec["random_transforms"] == []
