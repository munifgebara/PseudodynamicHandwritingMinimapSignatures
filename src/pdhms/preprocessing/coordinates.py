"""Coordinate transforms for rendering handwriting trajectories."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def fit_points_to_canvas(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    image_size: int,
    margin: int,
) -> NDArray[np.float64]:
    """Scale and center raw x/y points inside a square canvas."""

    if image_size <= 0:
        raise ValueError("image_size must be positive.")
    if margin < 0:
        raise ValueError("margin must be non-negative.")
    if image_size <= margin * 2:
        raise ValueError("image_size must be larger than twice the margin.")
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")
    if x.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    y_min = float(np.min(y))
    y_max = float(np.max(y))

    x_range = max(x_max - x_min, 1.0)
    y_range = max(y_max - y_min, 1.0)
    drawable_size = float(image_size - (margin * 2))
    scale = min(drawable_size / x_range, drawable_size / y_range)

    used_width = (x_max - x_min) * scale
    used_height = (y_max - y_min) * scale
    x_offset = margin + ((drawable_size - used_width) / 2.0)
    y_offset = margin + ((drawable_size - used_height) / 2.0)

    canvas_x = x_offset + ((x - x_min) * scale)
    canvas_y = y_offset + ((y - y_min) * scale)
    return np.column_stack((canvas_x, canvas_y)).astype(np.float64)
