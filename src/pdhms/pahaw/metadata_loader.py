"""Metadata loading hooks for future PaHaW label integration."""

from __future__ import annotations

from pathlib import Path


def metadata_path(dataset_root: Path) -> Path:
    """Return the default PaHaW metadata spreadsheet path."""

    return Path(dataset_root) / "PaHaW_files" / "corpus_PaHaW.xlsx"
