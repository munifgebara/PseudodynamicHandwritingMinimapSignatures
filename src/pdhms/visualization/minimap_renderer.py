"""Renderer for V1 pseudo-dynamic handwriting minimaps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
from PIL import Image, ImageDraw

from pdhms.config import (
    DEFAULT_AIR_COLOR,
    DEFAULT_AIR_DASH,
    DEFAULT_AIR_WIDTH,
    DEFAULT_BACKGROUND_COLOR,
    DEFAULT_CANVAS_MARGIN,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_WIDTH,
    DEFAULT_MIN_WIDTH,
)
from pdhms.pahaw.svc_loader import SVCData
from pdhms.preprocessing.coordinates import fit_points_to_canvas
from pdhms.preprocessing.kinematics import average_segment_values, compute_segment_velocities
from pdhms.preprocessing.normalization import (
    NormalizationStats,
    compute_normalization_stats,
    normalize_values,
)
from pdhms.visualization.color_mapping import (
    pressure_to_line_width,
    rgb_from_normalized_channels,
)


@dataclass(frozen=True)
class MinimapRenderConfig:
    """Configuration for V1 minimap rendering."""

    image_size: int = DEFAULT_IMAGE_SIZE
    margin: int = DEFAULT_CANVAS_MARGIN
    min_width: float = DEFAULT_MIN_WIDTH
    max_width: float = DEFAULT_MAX_WIDTH
    air_color: tuple[int, int, int] = DEFAULT_AIR_COLOR
    air_width: float = DEFAULT_AIR_WIDTH
    air_dash: tuple[float, float] = DEFAULT_AIR_DASH
    background_color: tuple[int, int, int] = DEFAULT_BACKGROUND_COLOR
    include_air: bool = True
    antialias_scale: int = 3


def render_minimap(
    data: SVCData,
    output_path: Path,
    *,
    normalization_stats: NormalizationStats | None = None,
    config: MinimapRenderConfig | None = None,
) -> Path:
    """Render and save one V1 minimap image."""

    image = render_minimap_image(
        data,
        normalization_stats=normalization_stats,
        config=config,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def render_minimap_image(
    data: SVCData,
    *,
    normalization_stats: NormalizationStats | None = None,
    config: MinimapRenderConfig | None = None,
) -> Image.Image:
    """Render one V1 minimap image in memory."""

    config = config or MinimapRenderConfig()
    scale = max(int(config.antialias_scale), 1)
    canvas_size = config.image_size * scale
    image = Image.new("RGB", (canvas_size, canvas_size), config.background_color)

    if len(data) < 2:
        return _downsample_if_needed(image, config.image_size, scale)

    stats = normalization_stats or compute_normalization_stats(data)
    draw = ImageDraw.Draw(image)
    points = fit_points_to_canvas(
        data.x,
        data.y,
        image_size=config.image_size,
        margin=config.margin,
    )
    points = points * scale

    velocities = compute_segment_velocities(data)
    altitude = average_segment_values(data.altitude)
    azimuth = average_segment_values(data.azimuth)
    pressure = average_segment_values(data.pressure)

    normalized_velocity = normalize_values(velocities, stats.velocity)
    normalized_altitude = normalize_values(altitude, stats.altitude)
    normalized_azimuth = normalize_values(azimuth, stats.azimuth)
    normalized_pressure = normalize_values(pressure, stats.pressure)

    for index in range(len(data) - 1):
        start = tuple(points[index])
        end = tuple(points[index + 1])
        is_surface_segment = data.state[index] > 0 and data.state[index + 1] > 0

        if is_surface_segment:
            color = rgb_from_normalized_channels(
                velocity=float(normalized_velocity[index]),
                altitude=float(normalized_altitude[index]),
                azimuth=float(normalized_azimuth[index]),
            )
            width = pressure_to_line_width(
                float(normalized_pressure[index]),
                min_width=config.min_width,
                max_width=config.max_width,
            )
            draw.line([start, end], fill=color, width=_scaled_width(width, scale))
        elif config.include_air:
            _draw_dashed_line(
                draw,
                start,
                end,
                fill=config.air_color,
                width=_scaled_width(config.air_width, scale),
                dash=tuple(item * scale for item in config.air_dash),
            )

    return _downsample_if_needed(image, config.image_size, scale)


def _scaled_width(width: float, scale: int) -> int:
    return max(1, int(round(width * scale)))


def _downsample_if_needed(image: Image.Image, image_size: int, scale: int) -> Image.Image:
    if scale == 1:
        return image
    return image.resize((image_size, image_size), Image.Resampling.LANCZOS)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    fill: tuple[int, int, int],
    width: int,
    dash: tuple[float, float],
) -> None:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 0:
        return

    dash_length = max(float(dash[0]), 0.1)
    gap_length = max(float(dash[1]), 0.1)
    unit_x = dx / length
    unit_y = dy / length
    distance = 0.0
    draw_segment = True

    while distance < length:
        segment_length = dash_length if draw_segment else gap_length
        next_distance = min(distance + segment_length, length)
        if draw_segment:
            segment_start = (
                start[0] + (unit_x * distance),
                start[1] + (unit_y * distance),
            )
            segment_end = (
                start[0] + (unit_x * next_distance),
                start[1] + (unit_y * next_distance),
            )
            draw.line([segment_start, segment_end], fill=fill, width=width)
        distance = next_distance
        draw_segment = not draw_segment
