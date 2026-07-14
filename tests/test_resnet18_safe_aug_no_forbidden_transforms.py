from __future__ import annotations

from pathlib import Path


SOURCE = Path("src/pdhms/ml/minimap_v2_resnet18.py")
RUNNER = Path("scripts/run_minimap_v2_resnet18_safe_aug.py")


def test_safe_aug_runner_contains_no_forbidden_torchvision_transforms() -> None:
    source = SOURCE.read_text(encoding="utf-8") + "\n" + RUNNER.read_text(encoding="utf-8")
    forbidden = [
        "RandomCrop(",
        "CenterCrop(",
        "RandomResizedCrop(",
        "RandomRotation(",
        "RandomAffine(",
        "RandomPerspective(",
        "HorizontalFlip(",
        "VerticalFlip(",
        "ColorJitter(",
        "RandomErasing(",
        "AutoAugment(",
        "RandAugment(",
        "TrivialAugment(",
        "AugMix(",
        "MixUp(",
        "CutMix(",
    ]
    assert all(name not in source for name in forbidden)


def test_safe_aug_runner_does_not_import_torchvision_transforms() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "torchvision.transforms" not in source
    assert "from torchvision import transforms" not in source
