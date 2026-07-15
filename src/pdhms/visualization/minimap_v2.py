"""Minimap Encoding V2 renderer.

Encoding V2 maps pressure to red, altitude to green, azimuth to blue, and
inverse log speed to stroke width. The renderer uses PaHaW `.svc` files only
for visual minimap generation; downstream models should consume PNG minimaps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import logging
import math
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from pdhms.pahaw.dataset_index import SVCFileInfo
from pdhms.pahaw.svc_loader import SVCData, load_svc_file
from pdhms.preprocessing.coordinates import fit_points_to_canvas

logger = logging.getLogger(__name__)

EPSILON = 1e-9


@dataclass(frozen=True)
class MinimapV2Config:
    """Configuration for deterministic Minimap Encoding V2 rendering."""

    image_size: int = 512
    margin: int = 20
    antialias_scale: int = 3
    encoding_version: str = "2.0"
    semantic_color: bool = True
    speed_width: bool = True
    semantic_channel_min: int = 30
    semantic_channel_max: int = 220
    stroke_width_min_px: int = 1
    stroke_width_max_px: int = 8
    fixed_width_px: int = 4
    pen_down_rgb: tuple[int, int, int] = (30, 30, 30)
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    pen_up_rgb: tuple[int, int, int] = (225, 225, 225)
    pen_up_dash: tuple[float, float] = (4.0, 4.0)
    include_air: bool = True


@dataclass(frozen=True)
class RobustRange:
    """Robust p05/p95 range used for one visual channel or width signal."""

    p05: float
    p95: float


@dataclass(frozen=True)
class TaskScalingProfile:
    """Label-independent task-level scaling profile for Encoding V2."""

    task_id: int
    speed_log: RobustRange
    pressure: RobustRange
    altitude: RobustRange
    azimuth: RobustRange
    file_count: int
    segment_count: int
    pen_down_pressure_count: int
    corrected_speed_segments: int
    device_used: str


@dataclass(frozen=True)
class SegmentEncoding:
    """Encoded per-segment colors, widths, and quality counters."""

    rgb: NDArray[np.uint8]
    stroke_width: NDArray[np.int16]
    is_surface: NDArray[np.bool_]
    speeds: NDArray[np.float64]
    speed_log: NDArray[np.float64]
    normalized_speed: NDArray[np.float64]
    normalized_pressure: NDArray[np.float64]
    normalized_altitude: NDArray[np.float64]
    normalized_azimuth: NDArray[np.float64]
    corrected_speed_segments: int
    warning_count: int


def v2_minimap_filename(info: SVCFileInfo) -> str:
    """Return the V2 minimap filename for one PaHaW file."""

    base = f"subject_{info.subject_id}_task_{info.task_id:02d}"
    if info.repetition_id != 1:
        base = f"{base}_rep_{info.repetition_id:02d}"
    return f"{base}_v2.png"


def compute_task_scaling_profiles(
    files: Sequence[SVCFileInfo],
    *,
    device: str = "cpu",
) -> dict[int, TaskScalingProfile]:
    """Compute task-level, label-independent scaling profiles.

    The profile uses all selected files for a task and never reads class labels.
    Percentiles are computed on CPU for deterministic behavior. CUDA can still
    be used later for vectorized segment encoding.
    """

    grouped: dict[int, list[SVCFileInfo]] = {}
    for info in files:
        grouped.setdefault(info.task_id, []).append(info)

    profiles: dict[int, TaskScalingProfile] = {}
    for task_id, task_files in sorted(grouped.items()):
        speed_logs: list[NDArray[np.float64]] = []
        pressures: list[NDArray[np.float64]] = []
        altitudes: list[NDArray[np.float64]] = []
        azimuths: list[NDArray[np.float64]] = []
        segment_count = 0
        pressure_count = 0
        corrected_count = 0

        for info in task_files:
            data = load_svc_file(info.path)
            if len(data) < 2:
                continue
            speeds, corrected = compute_segment_speeds(data)
            corrected_count += corrected
            segment_count += int(speeds.size)
            speed_logs.append(np.log1p(speeds))

            pen_down = np.asarray(data.state > 0, dtype=bool)
            valid_pressure = _finite_values(data.pressure[pen_down])
            pressure_count += int(valid_pressure.size)
            pressures.append(valid_pressure)
            altitudes.append(_finite_values(data.altitude))
            azimuths.append(_finite_values(data.azimuth))

        profiles[task_id] = TaskScalingProfile(
            task_id=task_id,
            speed_log=_robust_range(_concat_or_zero(speed_logs)),
            pressure=_robust_range(_concat_or_zero(pressures)),
            altitude=_robust_range(_concat_or_zero(altitudes)),
            azimuth=_robust_range(_concat_or_zero(azimuths)),
            file_count=len(task_files),
            segment_count=segment_count,
            pen_down_pressure_count=pressure_count,
            corrected_speed_segments=corrected_count,
            device_used=device,
        )
    return profiles


def compute_segment_speeds(data: SVCData) -> tuple[NDArray[np.float64], int]:
    """Compute finite segment speeds with deterministic fallbacks."""

    if len(data) < 2:
        return np.empty(0, dtype=np.float64), 0

    dx = np.diff(data.x.astype(np.float64))
    dy = np.diff(data.y.astype(np.float64))
    dt = np.diff(data.timestamp.astype(np.float64))
    distance = np.sqrt((dx * dx) + (dy * dy))
    raw_speed = np.divide(
        distance,
        dt,
        out=np.full_like(distance, np.nan, dtype=np.float64),
        where=dt > 0,
    )
    valid = np.isfinite(raw_speed) & (raw_speed >= 0)
    fallback = float(np.median(raw_speed[valid])) if np.any(valid) else 0.0
    speeds = np.empty_like(raw_speed, dtype=np.float64)
    corrected = 0
    previous = fallback

    for index, value in enumerate(raw_speed):
        if np.isfinite(value) and value >= 0:
            speeds[index] = float(value)
            previous = float(value)
        else:
            speeds[index] = previous
            corrected += 1

    speeds = np.nan_to_num(speeds, nan=fallback, posinf=fallback, neginf=0.0)
    speeds = np.clip(speeds, 0.0, None)
    return speeds.astype(np.float64), corrected


def encode_segments_v2(
    data: SVCData,
    profile: TaskScalingProfile,
    *,
    config: MinimapV2Config | None = None,
    device: str = "cpu",
    allow_cpu_fallback: bool = True,
) -> SegmentEncoding:
    """Encode one SVC file into V2 per-segment colors and stroke widths."""

    config = config or MinimapV2Config()
    speeds, corrected = compute_segment_speeds(data)
    if len(data) < 2:
        empty_float = np.empty(0, dtype=np.float64)
        return SegmentEncoding(
            rgb=np.empty((0, 3), dtype=np.uint8),
            stroke_width=np.empty(0, dtype=np.int16),
            is_surface=np.empty(0, dtype=bool),
            speeds=empty_float,
            speed_log=empty_float,
            normalized_speed=empty_float,
            normalized_pressure=empty_float,
            normalized_altitude=empty_float,
            normalized_azimuth=empty_float,
            corrected_speed_segments=corrected,
            warning_count=0,
        )

    pressure = average_segment_values(data.pressure)
    altitude = average_segment_values(data.altitude)
    azimuth = average_segment_values(data.azimuth)
    is_surface = (data.state[:-1] > 0) & (data.state[1:] > 0)

    if device == "cuda":
        try:
            (
                speed_log,
                norm_speed,
                norm_pressure,
                norm_altitude,
                norm_azimuth,
            ) = _normalize_with_torch(
                speeds,
                pressure,
                altitude,
                azimuth,
                profile,
                device=device,
            )
        except Exception as exc:  # pragma: no cover - hardware dependent
            if not allow_cpu_fallback:
                raise
            logger.warning("CUDA segment encoding failed; falling back to CPU: %s", exc)
            speed_log, norm_speed, norm_pressure, norm_altitude, norm_azimuth = (
                _normalize_with_numpy(speeds, pressure, altitude, azimuth, profile)
            )
    else:
        speed_log, norm_speed, norm_pressure, norm_altitude, norm_azimuth = (
            _normalize_with_numpy(speeds, pressure, altitude, azimuth, profile)
        )

    if config.semantic_color:
        color_min = config.semantic_channel_min
        color_span = config.semantic_channel_max - config.semantic_channel_min
        rgb = np.column_stack(
            [
                np.rint(color_min + color_span * norm_pressure),
                np.rint(color_min + color_span * norm_altitude),
                np.rint(color_min + color_span * norm_azimuth),
            ]
        )
        rgb = np.clip(rgb, color_min, config.semantic_channel_max).astype(np.uint8)
    else:
        rgb = np.tile(np.asarray(config.pen_down_rgb, dtype=np.uint8), (len(data) - 1, 1))

    if config.speed_width:
        width_range = config.stroke_width_max_px - config.stroke_width_min_px
        stroke_width = np.rint(config.stroke_width_max_px - width_range * norm_speed)
        stroke_width = np.clip(
            stroke_width,
            config.stroke_width_min_px,
            config.stroke_width_max_px,
        ).astype(np.int16)
    else:
        stroke_width = np.full(len(data) - 1, int(config.fixed_width_px), dtype=np.int16)

    warning_count = corrected + int(np.count_nonzero(~np.isfinite(speeds)))
    return SegmentEncoding(
        rgb=rgb,
        stroke_width=stroke_width,
        is_surface=np.asarray(is_surface, dtype=bool),
        speeds=speeds,
        speed_log=speed_log,
        normalized_speed=norm_speed,
        normalized_pressure=norm_pressure,
        normalized_altitude=norm_altitude,
        normalized_azimuth=norm_azimuth,
        corrected_speed_segments=corrected,
        warning_count=warning_count,
    )


def render_minimap_v2_image(
    data: SVCData,
    profile: TaskScalingProfile,
    *,
    config: MinimapV2Config | None = None,
    device: str = "cpu",
    allow_cpu_fallback: bool = True,
) -> tuple[Image.Image, SegmentEncoding]:
    """Render one V2 minimap image and return its segment encoding."""

    config = config or MinimapV2Config()
    scale = max(int(config.antialias_scale), 1)
    canvas_size = config.image_size * scale
    image = Image.new("RGB", (canvas_size, canvas_size), config.background_rgb)
    encoding = encode_segments_v2(
        data,
        profile,
        config=config,
        device=device,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    if len(data) < 2:
        return _downsample_if_needed(image, config.image_size, scale), encoding

    points = fit_points_to_canvas(
        data.x,
        data.y,
        image_size=config.image_size,
        margin=config.margin,
    )
    points = points * scale
    draw = ImageDraw.Draw(image)

    for index in range(len(data) - 1):
        start = tuple(points[index])
        end = tuple(points[index + 1])
        width = max(1, int(encoding.stroke_width[index]) * scale)
        if encoding.is_surface[index]:
            draw.line([start, end], fill=tuple(int(v) for v in encoding.rgb[index]), width=width)
        elif config.include_air:
            _draw_dashed_line(
                draw,
                start,
                end,
                fill=config.pen_up_rgb,
                width=width,
                dash=tuple(item * scale for item in config.pen_up_dash),
            )

    return _downsample_if_needed(image, config.image_size, scale), encoding


def render_minimap_v2(
    data: SVCData,
    output_path: Path,
    profile: TaskScalingProfile,
    *,
    config: MinimapV2Config | None = None,
    device: str = "cpu",
    allow_cpu_fallback: bool = True,
) -> tuple[Path, SegmentEncoding]:
    """Render and save one V2 minimap image."""

    image, encoding = render_minimap_v2_image(
        data,
        profile,
        config=config,
        device=device,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path, encoding


def build_image_manifest(
    *,
    info: SVCFileInfo,
    source_file: Path,
    output_file: Path,
    data: SVCData,
    profile: TaskScalingProfile,
    encoding: SegmentEncoding,
    image_size: tuple[int, int],
    duration_seconds: float,
) -> dict[str, object]:
    """Build a JSON-serializable manifest for one generated minimap."""

    output_file = Path(output_file)
    checksum = sha256_file(output_file) if output_file.exists() else None
    stroke_min = int(np.min(encoding.stroke_width)) if encoding.stroke_width.size else None
    stroke_max = int(np.max(encoding.stroke_width)) if encoding.stroke_width.size else None
    return {
        "subject_id": info.subject_id,
        "task_id": info.task_id,
        "source_file": str(source_file),
        "output_file": str(output_file),
        "encoding_version": "2.0",
        "checksum_sha256": checksum,
        "width": int(image_size[0]),
        "height": int(image_size[1]),
        "point_count": int(len(data)),
        "pen_down_point_count": int(np.count_nonzero(data.state > 0)),
        "pen_up_point_count": int(np.count_nonzero(data.state <= 0)),
        "speed_log_p05": profile.speed_log.p05,
        "speed_log_p95": profile.speed_log.p95,
        "pressure_p05": profile.pressure.p05,
        "pressure_p95": profile.pressure.p95,
        "minimum_stroke_width": stroke_min,
        "maximum_stroke_width": stroke_max,
        "warning_count": int(encoding.warning_count),
        "corrected_speed_segments": int(encoding.corrected_speed_segments),
        "generation_duration_seconds": float(duration_seconds),
    }


def save_scaling_profiles(
    profiles: dict[int, TaskScalingProfile],
    output_path: Path,
) -> None:
    """Save task scaling profiles as JSON."""

    payload = {
        f"task_{task_id:02d}": _profile_to_dict(profile)
        for task_id, profile in sorted(profiles.items())
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_scaling_profiles(path: Path) -> dict[int, TaskScalingProfile]:
    """Load task scaling profiles from JSON."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    profiles: dict[int, TaskScalingProfile] = {}
    for key, item in raw.items():
        task_id = int(str(key).split("_")[-1])
        profiles[task_id] = TaskScalingProfile(
            task_id=task_id,
            speed_log=RobustRange(**item["speed_log"]),
            pressure=RobustRange(**item["pressure"]),
            altitude=RobustRange(**item["altitude"]),
            azimuth=RobustRange(**item["azimuth"]),
            file_count=int(item["file_count"]),
            segment_count=int(item["segment_count"]),
            pen_down_pressure_count=int(item["pen_down_pressure_count"]),
            corrected_speed_segments=int(item["corrected_speed_segments"]),
            device_used=str(item.get("device_used", "cpu")),
        )
    return profiles


def profile_cpu_cuda_equivalence(
    files: Sequence[SVCFileInfo],
    profiles: dict[int, TaskScalingProfile],
    *,
    config: MinimapV2Config | None = None,
    max_subjects: int = 10,
) -> list[dict[str, object]]:
    """Compare CPU and CUDA segment encodings for selected subjects."""

    try:
        import torch
    except ImportError:
        return [
            {
                "status": "unavailable",
                "reason": "torch is not installed",
                "subject_id": None,
                "task_id": None,
            }
        ]

    if not torch.cuda.is_available():
        return [
            {
                "status": "unavailable",
                "reason": "CUDA is not available",
                "subject_id": None,
                "task_id": None,
            }
        ]

    selected_subjects = sorted({item.subject_id for item in files})[:max_subjects]
    selected = [item for item in files if item.subject_id in selected_subjects]
    rows: list[dict[str, object]] = []
    for info in selected:
        data = load_svc_file(info.path)
        profile = profiles[info.task_id]
        cpu = encode_segments_v2(data, profile, config=config, device="cpu")
        cuda = encode_segments_v2(data, profile, config=config, device="cuda")
        width_match = bool(np.array_equal(cpu.stroke_width, cuda.stroke_width))
        rgb_max_diff = (
            int(np.max(np.abs(cpu.rgb.astype(int) - cuda.rgb.astype(int))))
            if cpu.rgb.size and cuda.rgb.size
            else 0
        )
        speed_max_diff = (
            float(np.max(np.abs(cpu.normalized_speed - cuda.normalized_speed)))
            if cpu.normalized_speed.size and cuda.normalized_speed.size
            else 0.0
        )
        rows.append(
            {
                "subject_id": info.subject_id,
                "task_id": info.task_id,
                "status": "passed"
                if width_match and rgb_max_diff <= 1 and speed_max_diff <= 1e-6
                else "failed",
                "width_match": width_match,
                "rgb_max_abs_diff": rgb_max_diff,
                "normalized_speed_max_abs_diff": speed_max_diff,
                "segment_count": int(cpu.stroke_width.size),
            }
        )
    return rows


def average_segment_values(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Average point-level values into segment-level values."""

    if values.size < 2:
        return np.empty(0, dtype=np.float64)
    return ((values[:-1] + values[1:]) / 2.0).astype(np.float64)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 checksum for a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_with_numpy(
    speeds: NDArray[np.float64],
    pressure: NDArray[np.float64],
    altitude: NDArray[np.float64],
    azimuth: NDArray[np.float64],
    profile: TaskScalingProfile,
) -> tuple[NDArray[np.float64], ...]:
    speed_log = np.log1p(np.clip(speeds, 0.0, None))
    return (
        speed_log,
        _normalize_range(speed_log, profile.speed_log),
        _normalize_range(pressure, profile.pressure),
        _normalize_range(altitude, profile.altitude),
        _normalize_range(azimuth, profile.azimuth),
    )


def _normalize_with_torch(
    speeds: NDArray[np.float64],
    pressure: NDArray[np.float64],
    altitude: NDArray[np.float64],
    azimuth: NDArray[np.float64],
    profile: TaskScalingProfile,
    *,
    device: str,
) -> tuple[NDArray[np.float64], ...]:
    import torch

    torch_device = torch.device(device)

    def tensor(values: NDArray[np.float64]) -> "torch.Tensor":
        return torch.as_tensor(values, dtype=torch.float64, device=torch_device)

    speed_tensor = torch.clamp(tensor(speeds), min=0.0)
    speed_log = torch.log1p(speed_tensor)

    def normalize(values: "torch.Tensor", value_range: RobustRange) -> "torch.Tensor":
        denominator = max(value_range.p95 - value_range.p05, EPSILON)
        normalized = (values - value_range.p05) / denominator
        normalized = torch.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
        return torch.clamp(normalized, 0.0, 1.0)

    outputs = (
        speed_log,
        normalize(speed_log, profile.speed_log),
        normalize(tensor(pressure), profile.pressure),
        normalize(tensor(altitude), profile.altitude),
        normalize(tensor(azimuth), profile.azimuth),
    )
    return tuple(item.detach().cpu().numpy().astype(np.float64) for item in outputs)


def _normalize_range(values: NDArray[np.float64], value_range: RobustRange) -> NDArray[np.float64]:
    denominator = max(value_range.p95 - value_range.p05, EPSILON)
    normalized = (values.astype(np.float64) - value_range.p05) / denominator
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(normalized, 0.0, 1.0).astype(np.float64)


def _robust_range(values: NDArray[np.float64]) -> RobustRange:
    clean = _finite_values(values)
    if clean.size == 0:
        return RobustRange(0.0, 1.0)
    p05 = float(np.percentile(clean, 5))
    p95 = float(np.percentile(clean, 95))
    if not np.isfinite(p05):
        p05 = 0.0
    if not np.isfinite(p95):
        p95 = p05 + 1.0
    if abs(p95 - p05) < EPSILON:
        p95 = p05 + 1.0
    return RobustRange(p05=p05, p95=p95)


def _finite_values(values: NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def _concat_or_zero(arrays: Iterable[NDArray[np.float64]]) -> NDArray[np.float64]:
    non_empty = [array for array in arrays if array.size > 0]
    if not non_empty:
        return np.asarray([0.0], dtype=np.float64)
    return np.concatenate(non_empty).astype(np.float64)


def _profile_to_dict(profile: TaskScalingProfile) -> dict[str, object]:
    result = asdict(profile)
    result["speed_log"] = asdict(profile.speed_log)
    result["pressure"] = asdict(profile.pressure)
    result["altitude"] = asdict(profile.altitude)
    result["azimuth"] = asdict(profile.azimuth)
    return result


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
