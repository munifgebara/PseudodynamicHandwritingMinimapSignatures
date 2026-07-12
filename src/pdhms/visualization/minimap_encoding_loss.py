"""Exact V1 minimap encoding-loss audit.

The V1 minimap renderer maps normalized segment-level dynamic values to
visible RGB channels with ``round(30 + 190 * value)``. This module measures
that deterministic quantization loss exactly and, separately, measures the
observed loss when the already-rendered PNG is sampled at segment locations.
The PNG read-back measurement is intentionally separate because antialiasing,
stroke overlap, and line rasterization are not invertible.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from pdhms.config import (
    DEFAULT_CANVAS_MARGIN,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_WIDTH,
    DEFAULT_MIN_WIDTH,
)
from pdhms.pahaw.dataset_index import SVCFileInfo, select_svc_files
from pdhms.pahaw.svc_loader import SVCData, load_svc_file
from pdhms.preprocessing.coordinates import fit_points_to_canvas
from pdhms.preprocessing.kinematics import average_segment_values, compute_segment_velocities
from pdhms.preprocessing.normalization import (
    NormalizationStats,
    combine_normalization_stats,
    compute_normalization_stats,
    normalize_values,
)
from pdhms.utils.experiment_io import save_csv, save_json, save_markdown
from pdhms.utils.io import ensure_directory

CHANNELS = ("velocity", "altitude", "azimuth")
PRESSURE_CHANNEL = "pressure"
RGB_MIN = 30.0
RGB_SPAN = 190.0


@dataclass(frozen=True)
class EncodingLossAuditConfig:
    """Configuration for the minimap encoding-loss audit."""

    dataset_root: Path
    minimaps_root: Path
    output_root: Path
    tasks: tuple[int, ...] | None = None
    subjects: tuple[str, ...] | None = None
    limit: int | None = None
    normalization: str = "per_file"
    image_size: int = DEFAULT_IMAGE_SIZE
    margin: int = DEFAULT_CANVAS_MARGIN
    min_width: float = DEFAULT_MIN_WIDTH
    max_width: float = DEFAULT_MAX_WIDTH
    antialias_scale: int = 3
    sample_radius: int = 2
    segment_sample_limit: int = 100_000
    overwrite: bool = False
    issue_id: str = "GH-12"


@dataclass(frozen=True)
class EncodingLossAuditPaths:
    """Output directories used by the audit."""

    metrics_dir: Path
    figures_dir: Path
    reports_dir: Path


@dataclass
class FileLossResult:
    """Encoding-loss result for one SVC/minimap pair."""

    file_row: dict[str, Any]
    channel_rows: list[dict[str, Any]]
    pressure_row: dict[str, Any] | None
    normalization_row: dict[str, Any]
    segment_rows: list[dict[str, Any]]
    exact_errors: dict[str, NDArray[np.float64]]
    png_errors: dict[str, NDArray[np.float64]]
    pressure_errors: NDArray[np.float64]


def run_minimap_encoding_loss_audit(config: EncodingLossAuditConfig) -> dict[str, Any]:
    """Run the full encoding-loss audit and save metrics, reports, and figures."""

    paths = _prepare_output_paths(config)
    files = select_svc_files(
        config.dataset_root,
        subjects=config.subjects,
        tasks=config.tasks,
        limit=config.limit,
    )
    if not files:
        raise ValueError("No PaHaW .svc files matched the provided filters.")

    global_stats = _compute_global_stats(files) if config.normalization == "global" else None

    file_rows: list[dict[str, Any]] = []
    channel_rows: list[dict[str, Any]] = []
    pressure_rows: list[dict[str, Any]] = []
    normalization_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    exact_errors: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
    png_errors: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
    pressure_errors: list[NDArray[np.float64]] = []

    for info in files:
        result = analyze_svc_minimap_encoding_loss(info, config, normalization_stats=global_stats)
        file_rows.append(result.file_row)
        channel_rows.extend(result.channel_rows)
        normalization_rows.append(result.normalization_row)
        if result.pressure_row is not None:
            pressure_rows.append(result.pressure_row)
        if len(segment_rows) < config.segment_sample_limit:
            remaining = config.segment_sample_limit - len(segment_rows)
            segment_rows.extend(result.segment_rows[:remaining])
        for channel, errors in result.exact_errors.items():
            if errors.size:
                exact_errors[channel].append(errors)
        for channel, errors in result.png_errors.items():
            if errors.size:
                png_errors[channel].append(errors)
        if result.pressure_errors.size:
            pressure_errors.append(result.pressure_errors)

    channel_summary = _build_channel_summary(channel_rows, exact_errors, png_errors)
    task_summary = _build_task_summary(channel_rows)
    pressure_summary = _summarize_pressure(pressure_rows, pressure_errors)
    run_summary = _build_run_summary(
        config=config,
        files=files,
        file_rows=file_rows,
        channel_summary=channel_summary,
        pressure_summary=pressure_summary,
    )

    metrics_paths = _save_metrics(
        paths=paths,
        run_summary=run_summary,
        file_rows=file_rows,
        channel_rows=channel_rows,
        pressure_rows=pressure_rows,
        normalization_rows=normalization_rows,
        task_summary=task_summary,
        segment_rows=segment_rows,
    )
    figure_paths = _save_figures(
        paths=paths,
        channel_summary=channel_summary,
        task_summary=task_summary,
        exact_errors=exact_errors,
        png_errors=png_errors,
        pressure_errors=pressure_errors,
    )
    report_paths = _save_reports(
        paths=paths,
        config=config,
        run_summary=run_summary,
        channel_summary=channel_summary,
        task_summary=task_summary,
        pressure_summary=pressure_summary,
        metrics_paths=metrics_paths,
        figure_paths=figure_paths,
    )

    run_summary["generated_outputs"] = {
        "metrics": {key: str(path) for key, path in metrics_paths.items()},
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "reports": {key: str(path) for key, path in report_paths.items()},
    }
    save_json(run_summary, paths.metrics_dir / "encoding_loss_summary.json")
    return run_summary


def analyze_svc_minimap_encoding_loss(
    info: SVCFileInfo,
    config: EncodingLossAuditConfig,
    *,
    normalization_stats: NormalizationStats | None = None,
) -> FileLossResult:
    """Analyze exact encoding loss for one SVC file and its existing minimap PNG."""

    data = load_svc_file(info.path)
    stats = normalization_stats or compute_normalization_stats(data)
    minimap_path = config.minimaps_root / info.task_dir_name / info.minimap_filename
    image_array, image_size, png_status = _load_minimap_pixels(minimap_path, config.image_size)

    surface_mask = _surface_segment_mask(data)
    normalized = _normalized_segment_channels(data, stats)
    encoded = {channel: encode_normalized_rgb(normalized[channel]) for channel in CHANNELS}
    decoded = {channel: decode_rgb_to_normalized(encoded[channel]) for channel in CHANNELS}
    exact_errors = {
        channel: (decoded[channel] - normalized[channel])[surface_mask]
        for channel in CHANNELS
    }

    png_rgb = None
    png_errors: dict[str, NDArray[np.float64]] = {channel: np.empty(0) for channel in CHANNELS}
    png_distances = np.empty(0, dtype=np.float64)
    if image_array is not None and surface_mask.size:
        expected_rgb = np.column_stack([encoded[channel] for channel in CHANNELS])
        png_rgb, png_distances = _sample_png_segment_pixels(
            data=data,
            image=image_array,
            expected_rgb=expected_rgb,
            surface_mask=surface_mask,
            config=config,
            image_size=image_size,
        )
        decoded_png = decode_rgb_to_normalized(png_rgb.astype(np.float64))
        surface_values = np.column_stack([normalized[channel][surface_mask] for channel in CHANNELS])
        for index, channel in enumerate(CHANNELS):
            png_errors[channel] = decoded_png[:, index] - surface_values[:, index]

    pressure_values = normalized[PRESSURE_CHANNEL]
    pressure_error = compute_pressure_width_quantization_error(
        pressure_values,
        min_width=config.min_width,
        max_width=config.max_width,
        antialias_scale=config.antialias_scale,
    )[surface_mask]

    file_row = _build_file_row(
        info=info,
        data=data,
        minimap_path=minimap_path,
        png_status=png_status,
        surface_mask=surface_mask,
        image_size=image_size,
    )
    channel_rows = _build_file_channel_rows(
        info=info,
        minimap_path=minimap_path,
        normalized=normalized,
        encoded=encoded,
        exact_errors=exact_errors,
        png_errors=png_errors,
        png_distances=png_distances,
        surface_mask=surface_mask,
        png_status=png_status,
    )
    pressure_row = _build_pressure_row(info, minimap_path, pressure_error, surface_mask)
    normalization_row = _build_normalization_row(info, stats)
    segment_rows = _build_segment_rows(
        info=info,
        normalized=normalized,
        encoded=encoded,
        decoded=decoded,
        exact_errors=exact_errors,
        png_rgb=png_rgb,
        png_errors=png_errors,
        png_distances=png_distances,
        surface_mask=surface_mask,
    )

    return FileLossResult(
        file_row=file_row,
        channel_rows=channel_rows,
        pressure_row=pressure_row,
        normalization_row=normalization_row,
        segment_rows=segment_rows,
        exact_errors=exact_errors,
        png_errors=png_errors,
        pressure_errors=pressure_error,
    )


def encode_normalized_rgb(values: NDArray[np.float64]) -> NDArray[np.int16]:
    """Encode normalized values with the exact renderer RGB quantizer."""

    clipped = np.clip(values.astype(np.float64), 0.0, 1.0)
    return np.rint(RGB_MIN + (RGB_SPAN * clipped)).astype(np.int16)


def decode_rgb_to_normalized(values: NDArray[np.float64] | NDArray[np.int16]) -> NDArray[np.float64]:
    """Decode V1 RGB channel values back to approximate normalized values."""

    decoded = (values.astype(np.float64) - RGB_MIN) / RGB_SPAN
    return np.clip(decoded, 0.0, 1.0)


def compute_pressure_width_quantization_error(
    normalized_pressure: NDArray[np.float64],
    *,
    min_width: float,
    max_width: float,
    antialias_scale: int,
) -> NDArray[np.float64]:
    """Compute the exact normalized-pressure loss from integer drawing widths."""

    clipped = np.clip(normalized_pressure.astype(np.float64), 0.0, 1.0)
    width = min_width + ((max_width - min_width) * clipped)
    scaled_width = np.maximum(1.0, np.rint(width * max(int(antialias_scale), 1)))
    reconstructed_width = scaled_width / max(int(antialias_scale), 1)
    reconstructed = (reconstructed_width - min_width) / (max_width - min_width)
    return np.clip(reconstructed, 0.0, 1.0) - clipped


def _prepare_output_paths(config: EncodingLossAuditConfig) -> EncodingLossAuditPaths:
    metrics_dir = ensure_directory(config.output_root / "metrics" / "minimap_encoding_loss")
    figures_dir = ensure_directory(config.output_root / "figures" / "minimap_encoding_loss")
    reports_dir = ensure_directory(config.output_root / "reports" / "minimap_encoding_loss")
    if not config.overwrite:
        existing = [
            metrics_dir / "encoding_loss_summary.json",
            reports_dir / "encoding_loss_report.md",
        ]
        if any(path.exists() for path in existing):
            raise FileExistsError(
                "Minimap encoding-loss outputs already exist. Use --overwrite to replace them."
            )
    return EncodingLossAuditPaths(metrics_dir=metrics_dir, figures_dir=figures_dir, reports_dir=reports_dir)


def _compute_global_stats(files: Sequence[SVCFileInfo]) -> NormalizationStats:
    return combine_normalization_stats([compute_normalization_stats(load_svc_file(info.path)) for info in files])


def _surface_segment_mask(data: SVCData) -> NDArray[np.bool_]:
    if len(data) < 2:
        return np.zeros(0, dtype=bool)
    return (data.state[:-1] > 0) & (data.state[1:] > 0)


def _normalized_segment_channels(
    data: SVCData,
    stats: NormalizationStats,
) -> dict[str, NDArray[np.float64]]:
    if len(data) < 2:
        empty = np.empty(0, dtype=np.float64)
        return {
            "velocity": empty,
            "altitude": empty,
            "azimuth": empty,
            "pressure": empty,
        }
    return {
        "velocity": normalize_values(compute_segment_velocities(data), stats.velocity),
        "altitude": normalize_values(average_segment_values(data.altitude), stats.altitude),
        "azimuth": normalize_values(average_segment_values(data.azimuth), stats.azimuth),
        "pressure": normalize_values(average_segment_values(data.pressure), stats.pressure),
    }


def _load_minimap_pixels(
    minimap_path: Path,
    fallback_size: int,
) -> tuple[NDArray[np.uint8] | None, int, str]:
    if not minimap_path.exists():
        return None, fallback_size, "missing"
    try:
        image = Image.open(minimap_path).convert("RGB")
    except OSError:
        return None, fallback_size, "unreadable"
    width, height = image.size
    if width != height:
        status = "non_square"
    else:
        status = "loaded"
    return np.asarray(image, dtype=np.uint8), int(width), status


def _sample_png_segment_pixels(
    *,
    data: SVCData,
    image: NDArray[np.uint8],
    expected_rgb: NDArray[np.int16],
    surface_mask: NDArray[np.bool_],
    config: EncodingLossAuditConfig,
    image_size: int,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    points = fit_points_to_canvas(data.x, data.y, image_size=image_size, margin=config.margin)
    selected_indices = np.flatnonzero(surface_mask)
    sampled = np.zeros((selected_indices.size, 3), dtype=np.uint8)
    distances = np.zeros(selected_indices.size, dtype=np.float64)
    for output_index, segment_index in enumerate(selected_indices):
        midpoint = (points[segment_index] + points[segment_index + 1]) / 2.0
        rgb, distance = _sample_best_local_rgb(
            image=image,
            center_x=float(midpoint[0]),
            center_y=float(midpoint[1]),
            expected_rgb=expected_rgb[segment_index],
            radius=config.sample_radius,
        )
        sampled[output_index] = rgb
        distances[output_index] = distance
    return sampled, distances


def _sample_best_local_rgb(
    *,
    image: NDArray[np.uint8],
    center_x: float,
    center_y: float,
    expected_rgb: NDArray[np.int16],
    radius: int,
) -> tuple[NDArray[np.uint8], float]:
    height, width = image.shape[:2]
    x0 = int(np.clip(round(center_x), 0, width - 1))
    y0 = int(np.clip(round(center_y), 0, height - 1))
    radius = max(int(radius), 0)
    x_min = max(0, x0 - radius)
    x_max = min(width - 1, x0 + radius)
    y_min = max(0, y0 - radius)
    y_max = min(height - 1, y0 + radius)
    patch = image[y_min : y_max + 1, x_min : x_max + 1, :].reshape(-1, 3).astype(np.float64)
    expected = expected_rgb.astype(np.float64)
    distances = np.sqrt(np.sum((patch - expected) ** 2, axis=1))
    best_index = int(np.argmin(distances))
    return patch[best_index].astype(np.uint8), float(distances[best_index])


def _build_file_row(
    *,
    info: SVCFileInfo,
    data: SVCData,
    minimap_path: Path,
    png_status: str,
    surface_mask: NDArray[np.bool_],
    image_size: int,
) -> dict[str, Any]:
    return {
        "subject_id": info.subject_id,
        "task_id": info.task_id,
        "repetition_id": info.repetition_id,
        "svc_path": str(info.path),
        "minimap_path": str(minimap_path),
        "png_status": png_status,
        "image_size": image_size,
        "n_points": len(data),
        "n_segments": max(len(data) - 1, 0),
        "n_surface_segments": int(np.sum(surface_mask)),
        "n_air_or_mixed_segments": int(surface_mask.size - np.sum(surface_mask)),
    }


def _build_file_channel_rows(
    *,
    info: SVCFileInfo,
    minimap_path: Path,
    normalized: dict[str, NDArray[np.float64]],
    encoded: dict[str, NDArray[np.int16]],
    exact_errors: dict[str, NDArray[np.float64]],
    png_errors: dict[str, NDArray[np.float64]],
    png_distances: NDArray[np.float64],
    surface_mask: NDArray[np.bool_],
    png_status: str,
) -> list[dict[str, Any]]:
    rows = []
    for channel in CHANNELS:
        values = normalized[channel][surface_mask]
        channel_encoded = encoded[channel][surface_mask]
        exact = _summarize_error_array(exact_errors[channel])
        png = _summarize_error_array(png_errors[channel])
        rows.append(
            {
                "subject_id": info.subject_id,
                "task_id": info.task_id,
                "repetition_id": info.repetition_id,
                "channel": channel,
                "minimap_path": str(minimap_path),
                "png_status": png_status,
                "n_surface_segments": int(values.size),
                "exact_mae": exact["mae"],
                "exact_rmse": exact["rmse"],
                "exact_max_abs_error": exact["max_abs_error"],
                "exact_mean_signed_error": exact["mean_signed_error"],
                "exact_p95_abs_error": exact["p95_abs_error"],
                "png_sample_mae": png["mae"],
                "png_sample_rmse": png["rmse"],
                "png_sample_max_abs_error": png["max_abs_error"],
                "png_sample_mean_signed_error": png["mean_signed_error"],
                "png_sample_p95_abs_error": png["p95_abs_error"],
                "png_mean_rgb_distance": _safe_mean(png_distances),
                "unique_original_8bit_bins": int(np.unique(np.rint(values * 255)).size) if values.size else 0,
                "unique_encoded_rgb_levels": int(np.unique(channel_encoded).size) if channel_encoded.size else 0,
                "entropy_original_8bit": _entropy(np.rint(values * 255).astype(int)) if values.size else None,
                "entropy_encoded_rgb": _entropy(channel_encoded.astype(int), minlength=256) if values.size else None,
            }
        )
    return rows


def _build_pressure_row(
    info: SVCFileInfo,
    minimap_path: Path,
    pressure_error: NDArray[np.float64],
    surface_mask: NDArray[np.bool_],
) -> dict[str, Any] | None:
    if surface_mask.size == 0:
        return None
    summary = _summarize_error_array(pressure_error)
    return {
        "subject_id": info.subject_id,
        "task_id": info.task_id,
        "repetition_id": info.repetition_id,
        "channel": PRESSURE_CHANNEL,
        "minimap_path": str(minimap_path),
        "n_surface_segments": int(pressure_error.size),
        "line_width_quantization_mae": summary["mae"],
        "line_width_quantization_rmse": summary["rmse"],
        "line_width_quantization_max_abs_error": summary["max_abs_error"],
        "line_width_quantization_mean_signed_error": summary["mean_signed_error"],
        "line_width_quantization_p95_abs_error": summary["p95_abs_error"],
    }


def _build_normalization_row(info: SVCFileInfo, stats: NormalizationStats) -> dict[str, Any]:
    return {
        "subject_id": info.subject_id,
        "task_id": info.task_id,
        "repetition_id": info.repetition_id,
        "velocity_min": stats.velocity.minimum,
        "velocity_max": stats.velocity.maximum,
        "altitude_min": stats.altitude.minimum,
        "altitude_max": stats.altitude.maximum,
        "azimuth_min": stats.azimuth.minimum,
        "azimuth_max": stats.azimuth.maximum,
        "pressure_min": stats.pressure.minimum,
        "pressure_max": stats.pressure.maximum,
    }


def _build_segment_rows(
    *,
    info: SVCFileInfo,
    normalized: dict[str, NDArray[np.float64]],
    encoded: dict[str, NDArray[np.int16]],
    decoded: dict[str, NDArray[np.float64]],
    exact_errors: dict[str, NDArray[np.float64]],
    png_rgb: NDArray[np.uint8] | None,
    png_errors: dict[str, NDArray[np.float64]],
    png_distances: NDArray[np.float64],
    surface_mask: NDArray[np.bool_],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected_indices = np.flatnonzero(surface_mask)
    for surface_offset, segment_index in enumerate(selected_indices):
        for channel_index, channel in enumerate(CHANNELS):
            row = {
                "subject_id": info.subject_id,
                "task_id": info.task_id,
                "repetition_id": info.repetition_id,
                "segment_index": int(segment_index),
                "channel": channel,
                "normalized_value": float(normalized[channel][segment_index]),
                "encoded_rgb_value": int(encoded[channel][segment_index]),
                "decoded_quantized_value": float(decoded[channel][segment_index]),
                "exact_quantization_error": float(exact_errors[channel][surface_offset]),
                "png_rgb_value": None,
                "decoded_png_value": None,
                "png_readback_error": None,
                "png_rgb_distance": None,
            }
            if png_rgb is not None and png_rgb.size:
                rgb_value = int(png_rgb[surface_offset, channel_index])
                row.update(
                    {
                        "png_rgb_value": rgb_value,
                        "decoded_png_value": float(decode_rgb_to_normalized(np.asarray([rgb_value]))[0]),
                        "png_readback_error": float(png_errors[channel][surface_offset]),
                        "png_rgb_distance": float(png_distances[surface_offset]),
                    }
                )
            rows.append(row)
    return rows


def _build_channel_summary(
    channel_rows: Sequence[dict[str, Any]],
    exact_errors: dict[str, list[NDArray[np.float64]]],
    png_errors: dict[str, list[NDArray[np.float64]]],
) -> list[dict[str, Any]]:
    rows = []
    for channel in CHANNELS:
        exact = _join_errors(exact_errors[channel])
        png = _join_errors(png_errors[channel])
        channel_file_rows = [row for row in channel_rows if row["channel"] == channel]
        summary = {
            "channel": channel,
            "n_files": len(channel_file_rows),
            "n_surface_segments": int(sum(row["n_surface_segments"] for row in channel_file_rows)),
            "quantization_step_normalized": 1.0 / RGB_SPAN,
        }
        summary.update({f"exact_{key}": value for key, value in _summarize_error_array(exact).items()})
        summary.update({f"png_sample_{key}": value for key, value in _summarize_error_array(png).items()})
        rows.append(summary)
    return rows


def _build_task_summary(channel_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in channel_rows:
        grouped[(int(row["task_id"]), str(row["channel"]))].append(row)
    rows = []
    for (task_id, channel), group in sorted(grouped.items()):
        weight = np.asarray([item["n_surface_segments"] for item in group], dtype=float)
        exact_mae = _weighted_metric(group, "exact_mae", weight)
        png_mae = _weighted_metric(group, "png_sample_mae", weight)
        rows.append(
            {
                "task_id": task_id,
                "channel": channel,
                "n_files": len(group),
                "n_surface_segments": int(np.sum(weight)),
                "exact_mae": exact_mae,
                "png_sample_mae": png_mae,
                "exact_rmse": _weighted_metric(group, "exact_rmse", weight),
                "png_sample_rmse": _weighted_metric(group, "png_sample_rmse", weight),
            }
        )
    return rows


def _summarize_pressure(
    pressure_rows: Sequence[dict[str, Any]],
    pressure_errors: Sequence[NDArray[np.float64]],
) -> dict[str, Any]:
    joined = _join_errors(pressure_errors)
    summary = _summarize_error_array(joined)
    summary["n_files"] = len(pressure_rows)
    summary["n_surface_segments"] = int(joined.size)
    summary["note"] = (
        "Pressure is encoded as stroke width. This summary measures the exact "
        "integer line-width discretization before antialiasing; pressure is not "
        "uniquely recoverable from the final PNG when strokes overlap."
    )
    return summary


def _build_run_summary(
    *,
    config: EncodingLossAuditConfig,
    files: Sequence[SVCFileInfo],
    file_rows: Sequence[dict[str, Any]],
    channel_summary: Sequence[dict[str, Any]],
    pressure_summary: dict[str, Any],
) -> dict[str, Any]:
    missing_pngs = sum(1 for row in file_rows if row["png_status"] != "loaded")
    return {
        "github_issue": config.issue_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(config.dataset_root),
        "minimaps_root": str(config.minimaps_root),
        "normalization": config.normalization,
        "tasks": sorted({info.task_id for info in files}),
        "n_files": len(files),
        "n_subjects": len({info.subject_id for info in files}),
        "n_missing_or_unreadable_minimaps": int(missing_pngs),
        "total_surface_segments": int(sum(row["n_surface_segments"] for row in file_rows)),
        "rgb_quantization_model": "round(30 + 190 * normalized_value)",
        "rgb_quantization_step_normalized": 1.0 / RGB_SPAN,
        "pressure_width_model": (
            "min_width + (max_width - min_width) * normalized_pressure, then "
            "integer drawing width after antialias scaling"
        ),
        "absolute_recovery_note": (
            "The minimap PNG does not store per-file normalization ranges. Absolute "
            "raw values require sidecar min/max ranges and cannot be recovered from "
            "the PNG alone."
        ),
        "png_readback_note": (
            "PNG read-back metrics sample the best local pixel near each surface "
            "segment midpoint. They measure the rendered PNG, not a perfect inverse "
            "of rasterization."
        ),
        "channel_summary": list(channel_summary),
        "pressure_summary": pressure_summary,
        "input_checksum": _checksum_paths([info.path for info in files]),
    }


def _save_metrics(
    *,
    paths: EncodingLossAuditPaths,
    run_summary: dict[str, Any],
    file_rows: Sequence[dict[str, Any]],
    channel_rows: Sequence[dict[str, Any]],
    pressure_rows: Sequence[dict[str, Any]],
    normalization_rows: Sequence[dict[str, Any]],
    task_summary: Sequence[dict[str, Any]],
    segment_rows: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    metrics_paths = {
        "summary_json": paths.metrics_dir / "encoding_loss_summary.json",
        "by_file_csv": paths.metrics_dir / "encoding_loss_by_file.csv",
        "by_channel_csv": paths.metrics_dir / "encoding_loss_by_channel.csv",
        "by_task_csv": paths.metrics_dir / "encoding_loss_by_task.csv",
        "pressure_csv": paths.metrics_dir / "pressure_width_loss.csv",
        "normalization_ranges_csv": paths.metrics_dir / "normalization_ranges.csv",
        "segment_sample_csv": paths.metrics_dir / "segment_encoding_loss_sample.csv",
    }
    save_json(run_summary, metrics_paths["summary_json"])
    save_csv(file_rows, metrics_paths["by_file_csv"])
    save_csv(channel_rows, metrics_paths["by_channel_csv"])
    save_csv(task_summary, metrics_paths["by_task_csv"])
    save_csv(pressure_rows, metrics_paths["pressure_csv"])
    save_csv(normalization_rows, metrics_paths["normalization_ranges_csv"])
    save_csv(segment_rows, metrics_paths["segment_sample_csv"])
    return metrics_paths


def _save_figures(
    *,
    paths: EncodingLossAuditPaths,
    channel_summary: Sequence[dict[str, Any]],
    task_summary: Sequence[dict[str, Any]],
    exact_errors: dict[str, list[NDArray[np.float64]]],
    png_errors: dict[str, list[NDArray[np.float64]]],
    pressure_errors: Sequence[NDArray[np.float64]],
) -> dict[str, Path]:
    figure_paths = {
        "rgb_exact_mae": paths.figures_dir / "rgb_exact_quantization_mae.png",
        "rgb_png_mae": paths.figures_dir / "rgb_png_readback_mae.png",
        "exact_histograms": paths.figures_dir / "rgb_exact_quantization_error_histograms.png",
        "png_histograms": paths.figures_dir / "rgb_png_readback_error_histograms.png",
        "per_task_mae": paths.figures_dir / "per_task_channel_mae.png",
        "pressure_histogram": paths.figures_dir / "pressure_width_quantization_error.png",
    }
    _plot_summary_bars(
        channel_summary,
        metric="exact_mae",
        ylabel="Mean absolute normalized error",
        title="Exact RGB Quantization Loss by Channel",
        path=figure_paths["rgb_exact_mae"],
    )
    _plot_summary_bars(
        channel_summary,
        metric="png_sample_mae",
        ylabel="Mean absolute normalized error",
        title="Observed PNG Read-Back Loss by Channel",
        path=figure_paths["rgb_png_mae"],
    )
    _plot_error_histograms(
        {channel: _join_errors(values) for channel, values in exact_errors.items()},
        title="Exact RGB Quantization Error Distributions",
        path=figure_paths["exact_histograms"],
    )
    _plot_error_histograms(
        {channel: _join_errors(values) for channel, values in png_errors.items()},
        title="Observed PNG Read-Back Error Distributions",
        path=figure_paths["png_histograms"],
    )
    _plot_task_channel_mae(task_summary, figure_paths["per_task_mae"])
    _plot_pressure_histogram(_join_errors(pressure_errors), figure_paths["pressure_histogram"])
    return figure_paths


def _save_reports(
    *,
    paths: EncodingLossAuditPaths,
    config: EncodingLossAuditConfig,
    run_summary: dict[str, Any],
    channel_summary: Sequence[dict[str, Any]],
    task_summary: Sequence[dict[str, Any]],
    pressure_summary: dict[str, Any],
    metrics_paths: dict[str, Path],
    figure_paths: dict[str, Path],
) -> dict[str, Path]:
    report_paths = {
        "readme": paths.reports_dir / "README.md",
        "report": paths.reports_dir / "encoding_loss_report.md",
    }
    report = _build_report_markdown(
        config=config,
        run_summary=run_summary,
        channel_summary=channel_summary,
        task_summary=task_summary,
        pressure_summary=pressure_summary,
        metrics_paths=metrics_paths,
        figure_paths=figure_paths,
    )
    save_markdown(report, report_paths["report"])
    save_markdown(_build_readme_markdown(run_summary, report_paths["report"], figure_paths), report_paths["readme"])
    return report_paths


def _build_report_markdown(
    *,
    config: EncodingLossAuditConfig,
    run_summary: dict[str, Any],
    channel_summary: Sequence[dict[str, Any]],
    task_summary: Sequence[dict[str, Any]],
    pressure_summary: dict[str, Any],
    metrics_paths: dict[str, Path],
    figure_paths: dict[str, Path],
) -> str:
    channel_table = _markdown_table(
        [
            {
                "Channel": row["channel"],
                "Segments": row["n_surface_segments"],
                "Exact MAE": _fmt(row["exact_mae"]),
                "Exact max": _fmt(row["exact_max_abs_error"]),
                "PNG MAE": _fmt(row["png_sample_mae"]),
                "PNG max": _fmt(row["png_sample_max_abs_error"]),
            }
            for row in channel_summary
        ]
    )
    task_table = _markdown_table(
        [
            {
                "Task": row["task_id"],
                "Channel": row["channel"],
                "Segments": row["n_surface_segments"],
                "Exact MAE": _fmt(row["exact_mae"]),
                "PNG MAE": _fmt(row["png_sample_mae"]),
            }
            for row in task_summary
        ]
    )
    metrics_list = "\n".join(f"- `{path}`" for path in metrics_paths.values())
    figures_list = "\n".join(f"- `{path}`" for path in figure_paths.values())
    return f"""# Minimap Encoding Loss Audit

GitHub issue: {config.issue_id}

## Scope

This report quantifies information loss introduced by the V1 pseudo-dynamic
minimap encoding. It uses the same formulas as the renderer:

- velocity -> red channel;
- altitude -> green channel;
- azimuth -> blue channel;
- pressure -> stroke width.

The RGB loss is exact for the deterministic quantization step
`round(30 + 190 * normalized_value)`. PNG read-back loss is reported separately
because antialiasing, downsampling, and overlapping strokes make the rasterized
image non-invertible.

## Run Summary

- Files analyzed: {run_summary["n_files"]}
- Subjects analyzed: {run_summary["n_subjects"]}
- Tasks: {run_summary["tasks"]}
- Normalization: `{config.normalization}`
- Surface segments: {run_summary["total_surface_segments"]}
- Missing or unreadable minimaps: {run_summary["n_missing_or_unreadable_minimaps"]}

## RGB Channel Loss

{channel_table}

## Pressure Width Loss

- Surface segments: {pressure_summary["n_surface_segments"]}
- Exact line-width MAE: {_fmt(pressure_summary["mae"])}
- Exact line-width RMSE: {_fmt(pressure_summary["rmse"])}
- Exact line-width max absolute error: {_fmt(pressure_summary["max_abs_error"])}

Pressure is encoded as rendered line width. The integer drawing width loss is
measured exactly before antialiasing, but pressure cannot be uniquely recovered
from the final PNG when strokes overlap.

## Per-Task RGB Loss

{task_table}

## Interpretation Notes

- The PNG alone does not store the per-file min/max ranges used by
  normalization, so absolute raw values require sidecar metadata.
- Quantization loss is small and bounded by half of one RGB step in normalized
  units.
- PNG read-back loss is larger because it includes rendering effects, local
  antialiasing, and possible stroke overlap.
- This is an exploratory computational audit of representation fidelity, not a
  medical diagnostic analysis.

## Metrics

{metrics_list}

## Figures

{figures_list}
"""


def _build_readme_markdown(
    run_summary: dict[str, Any],
    report_path: Path,
    figure_paths: dict[str, Path],
) -> str:
    figure_list = "\n".join(f"- `{path.name}`" for path in figure_paths.values())
    return f"""# Minimap Encoding Loss Outputs

Open `{report_path.name}` first for the full interpretation.

Files analyzed: {run_summary["n_files"]}

Main figures:

{figure_list}
"""


def _plot_summary_bars(
    channel_summary: Sequence[dict[str, Any]],
    *,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
) -> None:
    ensure_directory(path.parent)
    labels = [str(row["channel"]) for row in channel_summary]
    values = [float(row.get(metric) or 0.0) for row in channel_summary]
    figure, axis = plt.subplots(figsize=(6.0, 4.2), dpi=150)
    axis.bar(labels, values, color=["#b4443f", "#4f8a3d", "#3c5f9d"])
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _plot_error_histograms(
    errors_by_channel: dict[str, NDArray[np.float64]],
    *,
    title: str,
    path: Path,
) -> None:
    ensure_directory(path.parent)
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=150, sharey=True)
    for axis, channel in zip(axes, CHANNELS):
        values = errors_by_channel.get(channel, np.empty(0))
        if values.size:
            axis.hist(values, bins=50, color="#4d6f91", alpha=0.85)
        else:
            axis.text(0.5, 0.5, "N/A", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(channel)
        axis.set_xlabel("Normalized error")
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Count")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _plot_task_channel_mae(task_summary: Sequence[dict[str, Any]], path: Path) -> None:
    ensure_directory(path.parent)
    tasks = sorted({int(row["task_id"]) for row in task_summary})
    x = np.arange(len(tasks))
    width = 0.24
    figure, axis = plt.subplots(figsize=(9.0, 4.6), dpi=150)
    for offset, channel in enumerate(CHANNELS):
        values = []
        for task in tasks:
            match = next(
                (row for row in task_summary if row["task_id"] == task and row["channel"] == channel),
                None,
            )
            values.append(float(match["exact_mae"]) if match else np.nan)
        axis.bar(x + ((offset - 1) * width), values, width=width, label=channel)
    axis.set_title("Exact RGB Quantization MAE by Task")
    axis.set_ylabel("Mean absolute normalized error")
    axis.set_xlabel("Task")
    axis.set_xticks(x, [f"{task:02d}" for task in tasks])
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _plot_pressure_histogram(errors: NDArray[np.float64], path: Path) -> None:
    ensure_directory(path.parent)
    figure, axis = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    if errors.size:
        axis.hist(errors, bins=50, color="#7661a8", alpha=0.85)
    else:
        axis.text(0.5, 0.5, "N/A", ha="center", va="center", transform=axis.transAxes)
    axis.set_title("Exact Pressure Line-Width Quantization Error")
    axis.set_xlabel("Normalized pressure error")
    axis.set_ylabel("Count")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _summarize_error_array(errors: NDArray[np.float64]) -> dict[str, float | int | None]:
    values = np.asarray(errors, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "max_abs_error": None,
            "mean_signed_error": None,
            "median_abs_error": None,
            "p95_abs_error": None,
        }
    abs_values = np.abs(values)
    return {
        "n": int(values.size),
        "mae": float(np.mean(abs_values)),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "max_abs_error": float(np.max(abs_values)),
        "mean_signed_error": float(np.mean(values)),
        "median_abs_error": float(np.median(abs_values)),
        "p95_abs_error": float(np.percentile(abs_values, 95)),
    }


def _join_errors(values: Iterable[NDArray[np.float64]]) -> NDArray[np.float64]:
    arrays = [np.asarray(value, dtype=np.float64) for value in values if np.asarray(value).size]
    if not arrays:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(arrays)


def _weighted_metric(rows: Sequence[dict[str, Any]], key: str, weights: NDArray[np.float64]) -> float | None:
    values = np.asarray([row.get(key) if row.get(key) is not None else np.nan for row in rows], dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return None
    return float(np.average(values[valid], weights=weights[valid]))


def _safe_mean(values: NDArray[np.float64]) -> float | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.mean(finite))


def _entropy(values: NDArray[np.int_] | NDArray[np.int16], *, minlength: int = 256) -> float:
    if values.size == 0:
        return 0.0
    clipped = np.clip(values.astype(int), 0, minlength - 1)
    counts = np.bincount(clipped, minlength=minlength).astype(float)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _checksum_paths(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: str(item)):
        digest.update(str(path).encode("utf-8"))
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(str(stat.st_size).encode("utf-8"))
        digest.update(str(int(stat.st_mtime_ns)).encode("utf-8"))
    return digest.hexdigest()


def _markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "N/A"
    headers = list(rows[0].keys())
    header = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(header_name, "")) for header_name in headers) + " |")
    return "\n".join([header, separator, *body])


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        if math.isnan(value):
            return "N/A"
        return f"{value:.6f}"
    return str(value)
