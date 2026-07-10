"""Kinematic calculations for PaHaW handwriting trajectories."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pdhms.pahaw.svc_loader import SVCData


def compute_segment_velocities(
    data: SVCData,
    *,
    epsilon: float = 1e-6,
) -> NDArray[np.float64]:
    """Compute velocity for each segment between consecutive points."""

    if len(data) < 2:
        return np.empty(0, dtype=np.float64)

    dx = np.diff(data.x)
    dy = np.diff(data.y)
    dt = np.maximum(np.diff(data.timestamp), epsilon)
    distance = np.sqrt((dx * dx) + (dy * dy))
    return distance / dt


def average_segment_values(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute segment-level averages from point-level values."""

    if values.size < 2:
        return np.empty(0, dtype=np.float64)
    return (values[:-1] + values[1:]) / 2.0
