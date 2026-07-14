"""XAI preprocessing must not use augmentation."""

from pathlib import Path

from pdhms.ml.minimap_v2_resnet18 import transform_specification


def test_xai_uses_validation_test_preprocessing_without_augmentation() -> None:
    spec = transform_specification()

    assert spec["no_augmentation"] is True
    assert spec["random_transforms"] == []


def test_xai_runner_does_not_import_safe_translation() -> None:
    source = Path("scripts/run_minimap_v2_resnet18_xai.py").read_text(encoding="utf-8")

    assert "SafeRandomCanvasTranslation" not in source

