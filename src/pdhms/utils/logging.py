"""Logging configuration helpers."""

from __future__ import annotations

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a compact default logging format."""

    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )
