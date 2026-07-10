"""I/O helpers."""

from __future__ import annotations

from pathlib import Path


def ensure_directory(path: Path) -> Path:
    """Create a directory if needed and return it."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
