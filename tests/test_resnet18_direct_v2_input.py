from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from pdhms.ml.minimap_v2_resnet18 import (
    FIXED_TASKS,
    ResNet18Config,
    deterministic_transform,
    load_allowed_samples,
    make_output_dirs,
)


def test_direct_resnet_loader_uses_only_minimap_v2_pngs_and_allowed_tasks(tmp_path: Path) -> None:
    config = ResNet18Config(
        minimaps_root=Path("dataset/minimaps_v2"),
        metadata=Path("dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx"),
        splits=Path("outputs/metrics/minimap_v2_best_ensemble/cv_splits.json"),
        output_root=tmp_path,
    )
    dirs = make_output_dirs(tmp_path)
    samples, summary = load_allowed_samples(config, dirs, logging.getLogger(__name__))

    assert {sample.task_id for sample in samples} == set(FIXED_TASKS)
    assert all(sample.encoding_version == "2.0" for sample in samples)
    assert all(sample.image_path.suffix.lower() == ".png" for sample in samples)
    assert all("_v2" in sample.image_path.name for sample in samples)
    assert summary["images_by_task"] == {"1": 72, "3": 75, "7": 75}
    assert summary["subjects"] == 75

    with Image.open(samples[0].image_path) as image:
        tensor = deterministic_transform(image)
    assert tuple(tensor.shape) == (3, 224, 224)
