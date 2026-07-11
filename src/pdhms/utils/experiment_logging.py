"""Logging helpers for long-running experiment scripts."""

from __future__ import annotations

import logging
from pathlib import Path

from pdhms.utils.io import ensure_directory


def configure_experiment_file_logging(log_path: Path, *, level: int = logging.INFO) -> None:
    """Add a file handler for experiment progress logs."""

    ensure_directory(Path(log_path).parent)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
