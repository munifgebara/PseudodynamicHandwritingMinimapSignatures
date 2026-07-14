from __future__ import annotations

import ast
from pathlib import Path


SOURCE = Path("src/pdhms/ml/minimap_v2_resnet18.py")
RUNNER = Path("scripts/run_minimap_v2_resnet18_safe_aug.py")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_safe_aug_pipeline_does_not_open_svc_files() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert ".svc" not in source.lower()


def test_safe_aug_pipeline_does_not_import_manual_descriptors() -> None:
    imports = imported_modules(SOURCE) | imported_modules(RUNNER)
    forbidden = {
        "pdhms.features.lpq_rgb",
        "pdhms.features.lbp_features",
        "pdhms.features.texture_descriptors",
        "pdhms.features.minimap_v2_texture_descriptors",
        "pdhms.features.visual_stroke_geometry",
        "pdhms.ml.minimap_v2_best_ensemble",
    }
    assert imports.isdisjoint(forbidden)
