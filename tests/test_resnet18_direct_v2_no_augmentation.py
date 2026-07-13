from __future__ import annotations

from pathlib import Path

from pdhms.ml.minimap_v2_resnet18 import transform_specification


def test_transform_specification_declares_no_augmentation() -> None:
    spec = transform_specification()
    assert spec["no_augmentation"] is True
    assert spec["random_transforms"] == []


def test_source_contains_no_random_torchvision_transforms() -> None:
    source = Path("src/pdhms/ml/minimap_v2_resnet18.py").read_text(encoding="utf-8")
    assert "from torchvision import transforms" not in source
    assert "torchvision.transforms" not in source
    assert ".Random" not in source
