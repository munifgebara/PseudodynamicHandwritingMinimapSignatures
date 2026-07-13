from __future__ import annotations

from pathlib import Path


def test_v2_best_sources_do_not_attempt_signal_file_access() -> None:
    suffix = "." + "svc"
    risky = (
        f'rglob("*{suffix}")',
        f"rglob('*{suffix}')",
        f'glob("*{suffix}")',
        f"glob('*{suffix}')",
        "open_" + "svc",
        "load_" + "svc",
    )
    paths = [
        Path("src/pdhms/ml/minimap_v2_best_ensemble.py"),
        Path("src/pdhms/features/lpq_rgb.py"),
        Path("src/pdhms/features/visual_stroke_geometry.py"),
        Path("scripts/run_minimap_v2_best_ensemble.py"),
    ]

    offenders = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        if any(pattern in text for pattern in risky):
            offenders.append(str(path))

    assert offenders == []
