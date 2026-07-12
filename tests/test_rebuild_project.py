from __future__ import annotations

from pathlib import Path

from scripts.rebuild_project import detect_cuda


def test_rebuild_cuda_detection_returns_status() -> None:
    metadata = detect_cuda()
    assert "available" in metadata


def test_rebuild_command_documented() -> None:
    text = Path("docs/REBUILDING_THE_PROJECT.md").read_text(encoding="utf-8")
    assert "scripts/rebuild_project.py" in text
    assert "--device cuda" in text
