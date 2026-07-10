"""Color and line-width mappings for V1 minimaps."""

from __future__ import annotations


def normalized_channel_to_rgb_value(value: float) -> int:
    """Map a normalized value to the visible RGB channel range."""

    clipped = min(max(float(value), 0.0), 1.0)
    return int(round(30 + (190 * clipped)))


def rgb_from_normalized_channels(
    *,
    velocity: float,
    altitude: float,
    azimuth: float,
) -> tuple[int, int, int]:
    """Create an RGB color from normalized V1 dynamic channels."""

    return (
        normalized_channel_to_rgb_value(velocity),
        normalized_channel_to_rgb_value(altitude),
        normalized_channel_to_rgb_value(azimuth),
    )


def pressure_to_line_width(
    pressure: float,
    *,
    min_width: float,
    max_width: float,
) -> float:
    """Map normalized pressure to a drawing width."""

    clipped = min(max(float(pressure), 0.0), 1.0)
    return min_width + ((max_width - min_width) * clipped)
