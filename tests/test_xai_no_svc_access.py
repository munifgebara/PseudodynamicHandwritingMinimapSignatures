"""XAI code must not access raw online handwriting files."""

from pathlib import Path


def test_xai_runner_does_not_reference_svc_files() -> None:
    source = Path("scripts/run_minimap_v2_resnet18_xai.py").read_text(encoding="utf-8")

    assert ".svc" not in source


def test_xai_modules_do_not_import_manual_descriptors() -> None:
    text = "\n".join(path.read_text(encoding="utf-8") for path in Path("src/pdhms/xai").glob("*.py"))

    forbidden = ["lpq", "hog", "lbp", "glcm", "visual_stroke_geometry", "minimap_v2_best_ensemble"]
    assert not any(term in text.lower() for term in forbidden)

