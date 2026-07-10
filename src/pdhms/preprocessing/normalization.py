"""Normalization helpers for minimap visual channels."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from pdhms.pahaw.svc_loader import SVCData
from pdhms.preprocessing.kinematics import compute_segment_velocities


@dataclass(frozen=True)
class ValueRange:
    """Minimum and maximum values for one normalized channel."""

    minimum: float
    maximum: float

    @classmethod
    def from_values(cls, values: NDArray[np.float64]) -> "ValueRange":
        """Create a range from finite numeric values."""

        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            return cls(0.0, 1.0)
        return cls(float(np.min(finite_values)), float(np.max(finite_values)))


@dataclass(frozen=True)
class NormalizationStats:
    """Normalization ranges for all V1 minimap channels."""

    velocity: ValueRange
    altitude: ValueRange
    azimuth: ValueRange
    pressure: ValueRange


def normalize_values(
    values: NDArray[np.float64],
    value_range: ValueRange,
    *,
    clip: bool = True,
) -> NDArray[np.float64]:
    """Normalize values to the [0, 1] interval."""

    span = value_range.maximum - value_range.minimum
    if span <= 0:
        normalized = np.zeros_like(values, dtype=np.float64)
    else:
        normalized = (values - value_range.minimum) / span
    if clip:
        normalized = np.clip(normalized, 0.0, 1.0)
    return normalized.astype(np.float64)


def compute_normalization_stats(data: SVCData) -> NormalizationStats:
    """Compute per-file normalization ranges for V1 channels."""

    return NormalizationStats(
        velocity=ValueRange.from_values(compute_segment_velocities(data)),
        altitude=ValueRange.from_values(data.altitude),
        azimuth=ValueRange.from_values(data.azimuth),
        pressure=ValueRange.from_values(data.pressure),
    )


def combine_normalization_stats(
    stats: Sequence[NormalizationStats],
) -> NormalizationStats:
    """Combine multiple normalization stats into one global range set."""

    if not stats:
        default = ValueRange(0.0, 1.0)
        return NormalizationStats(default, default, default, default)

    return NormalizationStats(
        velocity=_combine_ranges([item.velocity for item in stats]),
        altitude=_combine_ranges([item.altitude for item in stats]),
        azimuth=_combine_ranges([item.azimuth for item in stats]),
        pressure=_combine_ranges([item.pressure for item in stats]),
    )


def _combine_ranges(ranges: Sequence[ValueRange]) -> ValueRange:
    return ValueRange(
        minimum=min(item.minimum for item in ranges),
        maximum=max(item.maximum for item in ranges),
    )
