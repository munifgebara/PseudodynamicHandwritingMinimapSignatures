"""Preprocessing utilities for handwriting trajectories."""

from pdhms.preprocessing.coordinates import fit_points_to_canvas
from pdhms.preprocessing.kinematics import (
    compute_point_velocities,
    compute_segment_velocities,
)
from pdhms.preprocessing.normalization import (
    NormalizationStats,
    ValueRange,
    combine_normalization_stats,
    compute_normalization_stats,
    normalize_values,
)

__all__ = [
    "NormalizationStats",
    "ValueRange",
    "combine_normalization_stats",
    "compute_normalization_stats",
    "compute_point_velocities",
    "compute_segment_velocities",
    "fit_points_to_canvas",
    "normalize_values",
]
