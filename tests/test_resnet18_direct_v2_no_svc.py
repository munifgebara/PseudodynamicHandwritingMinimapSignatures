from __future__ import annotations

from pathlib import Path


def test_resnet_pipeline_never_references_svc_files() -> None:
    source = Path("src/pdhms/ml/minimap_v2_resnet18.py").read_text(encoding="utf-8").lower()
    runner = Path("scripts/run_minimap_v2_resnet18.py").read_text(encoding="utf-8").lower()
    assert ".svc" not in source
    assert ".svc" not in runner
    assert "rglob(\"*.svc\")" not in source
    assert "glob(\"*.svc\")" not in source
