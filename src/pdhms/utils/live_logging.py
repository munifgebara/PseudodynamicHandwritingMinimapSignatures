"""Live logging utilities for long-running experiments."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from pdhms.utils.io import ensure_directory


class FlushStreamHandler(logging.StreamHandler):
    """Stream handler that flushes after every record."""

    def emit(self, record: logging.LogRecord) -> None:
        """Emit and flush a log record."""

        super().emit(record)
        self.flush()


def configure_live_logging(
    log_path: Path,
    *,
    stream_logs: bool = True,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure root logging for simultaneous terminal and file output."""

    log_path = Path(log_path)
    ensure_directory(log_path.parent)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    if stream_logs:
        stream_handler = FlushStreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)

    return root


def log_progress(
    logger: logging.Logger,
    *,
    repeat: int,
    repeats: int,
    fold: int,
    folds: int,
    task: int | str,
    representation: str,
    classifier: str,
    stage: str,
    message: str = "",
    **fields: object,
) -> None:
    """Log a structured progress line for fold/task/model execution."""

    payload = {
        "repeat": f"{repeat}/{repeats}",
        "fold": f"{fold}/{folds}",
        "task": f"{int(task):02d}" if str(task).isdigit() else str(task),
        "representation": representation,
        "classifier": classifier,
        "stage": stage,
        **fields,
    }
    prefix = " ".join(f"{key}={value}" for key, value in payload.items())
    logger.info("%s%s", prefix, f" {message}" if message else "")
