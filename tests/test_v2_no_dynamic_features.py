from __future__ import annotations

from pathlib import Path

from pdhms.ml.minimap_v2_baseline_runner import resolve_minimap_root


def test_baseline_sources_do_not_open_original_signal_files() -> None:
    risky = ('rglob("*' + '.svc")', "load_svc", "open_svc")
    paths = [
        Path("src/pdhms/ml/minimap_v2_baseline_runner.py"),
        Path("scripts/run_minimap_v2_texture_baseline.py"),
    ]
    offenders = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        if any(pattern in text for pattern in risky):
            offenders.append(str(path))
    assert offenders == []


def test_resolve_minimap_root_falls_back_to_v2_folder() -> None:
    resolved = resolve_minimap_root(Path("dataset/minimaps"))

    assert resolved.name == "minimaps_v2"
