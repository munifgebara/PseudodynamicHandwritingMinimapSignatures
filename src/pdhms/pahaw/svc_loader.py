"""Loader for PaHaW `.svc` handwriting files."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

SVC_COLUMNS = (
    "y",
    "x",
    "timestamp",
    "state",
    "azimuth",
    "altitude",
    "pressure",
)


@dataclass(frozen=True)
class SVCData:
    """In-memory representation of one PaHaW `.svc` file."""

    path: Path
    points: NDArray[np.float64]

    column_names: ClassVar[tuple[str, ...]] = SVC_COLUMNS

    def __post_init__(self) -> None:
        if self.points.ndim != 2 or self.points.shape[1] != len(SVC_COLUMNS):
            raise ValueError(
                f"SVCData points must have shape (n, {len(SVC_COLUMNS)}); "
                f"got {self.points.shape}."
            )

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def column(self, name: str) -> NDArray[np.float64]:
        """Return a named SVC column."""

        try:
            index = SVC_COLUMNS.index(name)
        except ValueError as exc:
            raise KeyError(f"Unknown SVC column: {name}") from exc
        return self.points[:, index]

    @property
    def y(self) -> NDArray[np.float64]:
        """Y coordinates."""

        return self.column("y")

    @property
    def x(self) -> NDArray[np.float64]:
        """X coordinates."""

        return self.column("x")

    @property
    def timestamp(self) -> NDArray[np.float64]:
        """Timestamps in milliseconds."""

        return self.column("timestamp")

    @property
    def state(self) -> NDArray[np.float64]:
        """Pen state values: 1 for surface, 0 for in air."""

        return self.column("state")

    @property
    def azimuth(self) -> NDArray[np.float64]:
        """Pen azimuth values."""

        return self.column("azimuth")

    @property
    def altitude(self) -> NDArray[np.float64]:
        """Pen altitude values."""

        return self.column("altitude")

    @property
    def pressure(self) -> NDArray[np.float64]:
        """Pen pressure values."""

        return self.column("pressure")


def load_svc_file(path: Path, *, strict_count: bool = False) -> SVCData:
    """Load a PaHaW `.svc` file.

    The first line contains the expected point count. Remaining lines contain
    the seven numeric PaHaW columns in the order defined by `SVC_COLUMNS`.
    Point-count mismatches are non-fatal by default because some PaHaW files
    declare more samples than they contain.
    """

    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        first_line = file.readline().strip()

    try:
        expected_point_count = int(first_line)
    except ValueError as exc:
        raise ValueError(f"Invalid SVC point count in {path}: {first_line!r}") from exc

    if expected_point_count == 0:
        data = np.empty((0, len(SVC_COLUMNS)), dtype=np.float64)
    else:
        data = np.loadtxt(path, skiprows=1, dtype=np.float64)
        if data.size == 0:
            data = np.empty((0, len(SVC_COLUMNS)), dtype=np.float64)
        elif data.ndim == 1:
            data = data.reshape(1, -1)

    if data.shape[1] != len(SVC_COLUMNS):
        raise ValueError(
            f"Expected {len(SVC_COLUMNS)} columns in {path}, got {data.shape[1]}."
        )

    if strict_count and data.shape[0] != expected_point_count:
        raise ValueError(
            f"Expected {expected_point_count} points in {path}, got {data.shape[0]}."
        )
    if not strict_count and data.shape[0] != expected_point_count:
        logger.warning(
            "SVC point count mismatch in %s: expected %s, got %s. "
            "Using available rows.",
            path,
            expected_point_count,
            data.shape[0],
        )

    return SVCData(path=path, points=data)
