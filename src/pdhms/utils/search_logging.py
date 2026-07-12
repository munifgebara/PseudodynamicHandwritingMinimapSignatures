"""Logging helpers for grid-search experiments."""

from __future__ import annotations

import logging
from pathlib import Path

from pdhms.utils.live_logging import configure_live_logging


def configure_search_logging(log_path: Path, *, stream_logs: bool = True) -> logging.Logger:
    """Configure live logging for a minimap texture search run."""

    return configure_live_logging(log_path, stream_logs=stream_logs, level=logging.INFO)


def log_search_event(logger: logging.Logger, **fields: object) -> None:
    """Write one structured search progress event."""

    logger.info(" ".join(f"{key}={value}" for key, value in fields.items()))
