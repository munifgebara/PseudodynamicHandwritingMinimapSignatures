"""Direct dynamic feature extraction from PaHaW online handwriting signals."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, pi
from pathlib import Path
from typing import Any, Sequence
import warnings

import numpy as np

from pdhms.pahaw.svc_loader import SVCData, load_svc_file
from pdhms.pahaw.svc_integrity import audit_svc_file


@dataclass(frozen=True)
class DynamicFeatureResult:
    """Feature extraction result for one subject/task SVC file."""

    subject_id: str
    task_id: int
    path: Path
    features: dict[str, float]
    warnings: tuple[str, ...]


def extract_dynamic_features_from_file(
    path: Path,
    *,
    subject_id: str,
    task_id: int,
) -> DynamicFeatureResult:
    """Load one `.svc` file and extract direct dynamic features."""

    extraction_warnings: list[str] = []
    audit = audit_svc_file(path)
    if audit.status != "valid":
        extraction_warnings.append(f"svc_integrity_status={audit.status}")
    try:
        data = load_svc_file(path, strict_count=False)
    except Exception as exc:  # pragma: no cover - exercised by integration runs
        extraction_warnings.append(f"unreadable_svc: {exc}")
        return DynamicFeatureResult(
            subject_id=subject_id,
            task_id=task_id,
            path=Path(path),
            features=_empty_feature_dict(),
            warnings=tuple(extraction_warnings),
        )
    features, feature_warnings = extract_dynamic_features(data)
    extraction_warnings.extend(feature_warnings)
    return DynamicFeatureResult(
        subject_id=subject_id,
        task_id=task_id,
        path=Path(path),
        features=features,
        warnings=tuple(extraction_warnings),
    )


def extract_dynamic_features(data: SVCData) -> tuple[dict[str, float], tuple[str, ...]]:
    """Extract dynamic handwriting features from loaded PaHaW samples."""

    warn: list[str] = []
    if len(data) < 2:
        warn.append("insufficient_rows")
        return _empty_feature_dict(), tuple(warn)

    x = _finite(data.x)
    y = _finite(data.y)
    timestamp = _finite(data.timestamp)
    state = _finite(data.state)
    azimuth = _finite(data.azimuth)
    altitude = _finite(data.altitude)
    pressure = _finite(data.pressure)

    dt_ms = np.diff(timestamp)
    if np.any(dt_ms <= 0):
        warn.append("non_positive_timestamp_deltas")
    dt = np.maximum(dt_ms / 1000.0, 1e-6)
    dx = np.diff(x)
    dy = np.diff(y)
    segment_distance = np.sqrt(dx * dx + dy * dy)
    velocity = _safe_divide(segment_distance, dt)
    acceleration = _safe_diff_over_time(velocity, dt[1:])
    jerk = _safe_diff_over_time(acceleration, dt[2:])

    pen_down = state > 0.5
    segment_down = pen_down[:-1] & pen_down[1:]
    segment_up = ~segment_down
    total_duration = max(float((timestamp[-1] - timestamp[0]) / 1000.0), 0.0)
    down_durations = dt[segment_down]
    up_durations = dt[segment_up]
    pauses = dt[velocity < max(float(np.nanpercentile(velocity, 10)), 1e-9)]

    width = float(np.nanmax(x) - np.nanmin(x)) if len(x) else 0.0
    height = float(np.nanmax(y) - np.nanmin(y)) if len(y) else 0.0
    area = max(width * height, 1e-9)
    net_displacement = float(np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2))
    total_distance = float(np.nansum(segment_distance))

    orientation = np.arctan2(dy, dx)
    curvature = _curvature(dx, dy)
    centered_velocity = velocity - float(np.nanmean(velocity))

    features: dict[str, float] = {
        "duration_total_s": total_duration,
        "duration_pen_down_s": float(np.nansum(down_durations)),
        "duration_pen_up_s": float(np.nansum(up_durations)),
        "pen_down_ratio": float(np.mean(pen_down)),
        "pen_up_ratio": float(1.0 - np.mean(pen_down)),
        "sample_count": float(len(data)),
        "estimated_sampling_hz": float((len(data) - 1) / max(total_duration, 1e-6)),
        "pause_count": float(len(pauses)),
        "pause_duration_mean_s": _mean(pauses),
        "pause_duration_max_s": _max(pauses),
        "distance_total": total_distance,
        "distance_pen_down": float(np.nansum(segment_distance[segment_down])),
        "distance_pen_up": float(np.nansum(segment_distance[segment_up])),
        "net_displacement": net_displacement,
        "bbox_width": width,
        "bbox_height": height,
        "bbox_area": area,
        "bbox_aspect_ratio": float(width / max(height, 1e-9)),
        "trace_density": float(total_distance / area),
        "length_normalized_by_area": float(total_distance / area),
        "direction_change_count": float(_direction_change_count(orientation)),
        "orientation_entropy": _entropy_hist(orientation, bins=12, range_=(-pi, pi)),
        "curvature_mean": _mean(np.abs(curvature)),
        "curvature_max": _max(np.abs(curvature)),
        "curvature_variation": _std(curvature),
        "tortuosity": float(total_distance / max(net_displacement, 1e-9)),
        "straightness_ratio": float(net_displacement / max(total_distance, 1e-9)),
        "velocity_zero_crossing_rate": _zero_crossing_rate(centered_velocity),
        "velocity_high_frequency_energy": _high_frequency_energy(velocity),
        "velocity_high_low_energy_ratio": _high_low_energy_ratio(velocity),
        "velocity_spectral_entropy": _spectral_entropy(velocity),
        "velocity_dominant_frequency": _dominant_frequency(velocity, dt),
        "velocity_autocorrelation_peak": _autocorrelation_peak(velocity),
        "local_direction_inversions": float(_direction_change_count(orientation, threshold=np.pi / 2)),
    }
    features.update(_distribution_features("velocity", velocity))
    features.update(_distribution_features("velocity_pen_down", velocity[segment_down]))
    features.update(_distribution_features("velocity_pen_up", velocity[segment_up]))
    features.update(_distribution_features("acceleration", acceleration))
    features.update(_distribution_features("jerk_abs", np.abs(jerk)))
    features.update(_pressure_features(pressure, pen_down))
    features.update(_angular_features(azimuth, timestamp))
    features.update(_distribution_features("altitude", altitude))
    features["altitude_total_variation"] = _total_variation(altitude)
    features["altitude_change_velocity_mean"] = _mean(np.abs(_safe_diff_over_time(altitude, np.r_[dt[0], dt])))
    features.update(_orientation_histogram(orientation, bins=8))

    return _sanitize_features(features), tuple(warn)


def circular_mean(values: Sequence[float]) -> float:
    """Return the circular mean angle in radians."""

    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return 0.0
    return float(atan2(float(np.nanmean(np.sin(array))), float(np.nanmean(np.cos(array)))))


def circular_std(values: Sequence[float]) -> float:
    """Return circular standard deviation in radians."""

    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return 0.0
    sin_mean = float(np.nanmean(np.sin(array)))
    cos_mean = float(np.nanmean(np.cos(array)))
    resultant = min(max(np.sqrt(sin_mean * sin_mean + cos_mean * cos_mean), 1e-12), 1.0)
    return float(np.sqrt(-2.0 * np.log(resultant)))


def velocity_from_samples(x: Sequence[float], y: Sequence[float], timestamp_ms: Sequence[float]) -> np.ndarray:
    """Compute finite velocity values from positions and timestamps."""

    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    t_array = np.asarray(timestamp_ms, dtype=float)
    dt = np.maximum(np.diff(t_array) / 1000.0, 1e-6)
    distance = np.sqrt(np.diff(x_array) ** 2 + np.diff(y_array) ** 2)
    return np.nan_to_num(distance / dt, nan=0.0, posinf=0.0, neginf=0.0)


def acceleration_from_velocity(velocity: Sequence[float], timestamp_ms: Sequence[float]) -> np.ndarray:
    """Compute finite acceleration with repeated timestamp protection."""

    velocity_array = np.asarray(velocity, dtype=float)
    t_array = np.asarray(timestamp_ms, dtype=float)
    if len(velocity_array) < 2:
        return np.zeros(0, dtype=float)
    dt = np.maximum(np.diff(t_array[: len(velocity_array)]) / 1000.0, 1e-6)
    return _safe_diff_over_time(velocity_array, dt)


def dynamic_feature_dictionary() -> list[dict[str, str]]:
    """Return documentation rows for generated dynamic features."""

    rows = []
    categories = {
        "duration": "Temporal timing information from timestamps and pen state.",
        "distance": "Spatial path length and displacement descriptors.",
        "velocity": "Point-to-point speed derived from position over time.",
        "acceleration": "First temporal derivative of velocity.",
        "jerk": "Temporal derivative of acceleration.",
        "pressure": "Pressure descriptors computed on pen-down samples only.",
        "azimuth": "Circular pen azimuth statistics.",
        "altitude": "Pen altitude distribution and variation.",
        "orientation": "Trajectory direction and curvature descriptors.",
    }
    for prefix, description in categories.items():
        rows.append(
            {
                "feature_family": prefix,
                "formula": description,
                "unit": "derived",
                "signal": "PaHaW .svc columns",
                "sample_scope": "pen-down, pen-up, or all samples as encoded in feature name",
                "missing_value_policy": "Finite imputation in model pipeline after extraction",
                "computational_interpretation": description,
            }
        )
    return rows


def _distribution_features(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_median": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_p10": 0.0,
            f"{prefix}_p25": 0.0,
            f"{prefix}_p75": 0.0,
            f"{prefix}_p90": 0.0,
            f"{prefix}_cv": 0.0,
            f"{prefix}_rms": 0.0,
            f"{prefix}_skewness": 0.0,
            f"{prefix}_kurtosis": 0.0,
            f"{prefix}_peak_count": 0.0,
            f"{prefix}_low_segment_count": 0.0,
        }
    mean = float(np.mean(values))
    std = float(np.std(values))
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_std": std,
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_p10": float(np.percentile(values, 10)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_cv": float(std / max(abs(mean), 1e-9)),
        f"{prefix}_rms": float(np.sqrt(np.mean(values * values))),
        f"{prefix}_skewness": _skewness(values),
        f"{prefix}_kurtosis": _kurtosis(values),
        f"{prefix}_peak_count": float(_peak_count(values)),
        f"{prefix}_low_segment_count": float(np.sum(values <= np.percentile(values, 10))),
    }


def _pressure_features(pressure: np.ndarray, pen_down: np.ndarray) -> dict[str, float]:
    down_pressure = pressure[pen_down]
    features = _distribution_features("pressure_pen_down", down_pressure)
    features["pressure_total_variation"] = _total_variation(down_pressure)
    features["pressure_abrupt_change_count"] = float(_peak_count(np.abs(np.diff(down_pressure))))
    return features


def _angular_features(azimuth: np.ndarray, timestamp_ms: np.ndarray) -> dict[str, float]:
    azimuth = np.asarray(azimuth, dtype=float)
    dt = np.maximum(np.diff(timestamp_ms) / 1000.0, 1e-6)
    angular_delta = np.angle(np.exp(1j * np.diff(azimuth)))
    angular_velocity = np.abs(_safe_divide(angular_delta, dt))
    return {
        "azimuth_circular_mean": circular_mean(azimuth),
        "azimuth_circular_std": circular_std(azimuth),
        "azimuth_circular_variation": float(1.0 - np.exp(-(circular_std(azimuth) ** 2) / 2.0)),
        "azimuth_angular_range": float(np.max(azimuth) - np.min(azimuth)) if azimuth.size else 0.0,
        "azimuth_angular_velocity_mean": _mean(angular_velocity),
        "azimuth_angular_velocity_max": _max(angular_velocity),
        "azimuth_abrupt_change_count": float(_peak_count(np.abs(angular_delta))),
    }


def _orientation_histogram(orientation: np.ndarray, *, bins: int) -> dict[str, float]:
    if orientation.size == 0:
        return {f"orientation_hist_bin_{index:02d}": 0.0 for index in range(bins)}
    hist, _ = np.histogram(orientation, bins=bins, range=(-pi, pi))
    total = float(np.sum(hist))
    if total <= 0:
        return {f"orientation_hist_bin_{index:02d}": 0.0 for index in range(bins)}
    return {f"orientation_hist_bin_{index:02d}": float(value / total) for index, value in enumerate(hist)}


def _curvature(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    if len(dx) < 2:
        return np.zeros(0, dtype=float)
    ddx = np.diff(dx)
    ddy = np.diff(dy)
    denom = np.maximum((dx[:-1] * dx[:-1] + dy[:-1] * dy[:-1]) ** 1.5, 1e-9)
    return np.nan_to_num((dx[:-1] * ddy - dy[:-1] * ddx) / denom)


def _safe_diff_over_time(values: Sequence[float], dt: Sequence[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    dt_array = np.asarray(dt, dtype=float)
    if values_array.size < 2:
        return np.zeros(0, dtype=float)
    effective_dt = np.maximum(dt_array[: values_array.size - 1], 1e-6)
    return np.nan_to_num(np.diff(values_array) / effective_dt, nan=0.0, posinf=0.0, neginf=0.0)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(numerator / denominator, nan=0.0, posinf=0.0, neginf=0.0)


def _finite(values: Sequence[float]) -> np.ndarray:
    return np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def _mean(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else 0.0


def _std(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.std(values)) if values.size else 0.0


def _max(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.max(values)) if values.size else 0.0


def _skewness(values: np.ndarray) -> float:
    std = float(np.std(values))
    if std <= 1e-12:
        return 0.0
    centered = values - float(np.mean(values))
    return float(np.mean((centered / std) ** 3))


def _kurtosis(values: np.ndarray) -> float:
    std = float(np.std(values))
    if std <= 1e-12:
        return 0.0
    centered = values - float(np.mean(values))
    return float(np.mean((centered / std) ** 4) - 3.0)


def _peak_count(values: np.ndarray) -> int:
    values = np.asarray(values, dtype=float)
    if values.size < 3:
        return 0
    threshold = float(np.mean(values) + np.std(values))
    return int(np.sum((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:]) & (values[1:-1] > threshold)))


def _total_variation(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return 0.0
    return float(np.sum(np.abs(np.diff(values))))


def _direction_change_count(orientation: np.ndarray, *, threshold: float = np.pi / 4) -> int:
    if orientation.size < 2:
        return 0
    delta = np.abs(np.angle(np.exp(1j * np.diff(orientation))))
    return int(np.sum(delta > threshold))


def _zero_crossing_rate(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return 0.0
    signs = np.sign(values)
    return float(np.mean(signs[1:] != signs[:-1]))


def _entropy_hist(values: np.ndarray, *, bins: int, range_: tuple[float, float]) -> float:
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, range=range_)
    total = float(np.sum(hist))
    if total <= 0:
        return 0.0
    probabilities = hist.astype(float) / total
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _spectral_power(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    if values.size < 4:
        return np.zeros(0), np.zeros(0)
    centered = values - float(np.mean(values))
    spectrum = np.fft.rfft(centered)
    power = np.abs(spectrum) ** 2
    freqs = np.fft.rfftfreq(values.size, d=1.0)
    return freqs[1:], power[1:]


def _spectral_entropy(values: np.ndarray) -> float:
    _, power = _spectral_power(values)
    total = float(np.sum(power))
    if total <= 0:
        return 0.0
    probabilities = power / total
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)) / max(np.log2(len(probabilities)), 1.0))


def _high_frequency_energy(values: np.ndarray) -> float:
    freqs, power = _spectral_power(values)
    if power.size == 0:
        return 0.0
    cutoff = float(np.median(freqs))
    return float(np.sum(power[freqs >= cutoff]))


def _high_low_energy_ratio(values: np.ndarray) -> float:
    freqs, power = _spectral_power(values)
    if power.size == 0:
        return 0.0
    cutoff = float(np.median(freqs))
    high = float(np.sum(power[freqs >= cutoff]))
    low = float(np.sum(power[freqs < cutoff]))
    return high / max(low, 1e-9)


def _dominant_frequency(values: np.ndarray, dt: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size < 4:
        return 0.0
    mean_dt = float(np.mean(dt)) if dt.size else 1.0
    centered = values - float(np.mean(values))
    power = np.abs(np.fft.rfft(centered)) ** 2
    freqs = np.fft.rfftfreq(values.size, d=max(mean_dt, 1e-6))
    if len(power) <= 1:
        return 0.0
    index = int(np.argmax(power[1:]) + 1)
    return float(freqs[index])


def _autocorrelation_peak(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size < 3:
        return 0.0
    centered = values - float(np.mean(values))
    denom = float(np.dot(centered, centered))
    if denom <= 0:
        return 0.0
    corr = np.correlate(centered, centered, mode="full")[values.size - 1 :] / denom
    return float(np.max(corr[1:])) if corr.size > 1 else 0.0


def _sanitize_features(features: dict[str, float]) -> dict[str, float]:
    return {
        key: float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))
        for key, value in sorted(features.items())
    }


def _empty_feature_dict() -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dummy = SVCData(path=Path("empty.svc"), points=np.array([[0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0]], dtype=float))
        features, _ = extract_dynamic_features(dummy)
    return {key: 0.0 for key in features}
