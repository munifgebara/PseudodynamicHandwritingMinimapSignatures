"""Audit mathematical fidelity of V1 minimap visual encoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from pdhms.pahaw.dataset_index import list_svc_files
from pdhms.pahaw.svc_loader import load_svc_file
from pdhms.preprocessing.kinematics import compute_segment_velocities
from pdhms.preprocessing.normalization import compute_normalization_stats, normalize_values


@dataclass(frozen=True)
class EncodingFidelityResult:
    """Encoding fidelity metrics for one normalized signal."""

    channel: str
    mae: float
    rmse: float
    max_error: float
    unique_levels: int
    collapsed_level_percent: float
    entropy_before: float
    entropy_after: float
    n_values: int


def audit_encoding_fidelity(
    dataset_root: Path,
    *,
    tasks: Sequence[int] | None = None,
    limit_files: int | None = None,
) -> dict[str, object]:
    """Estimate quantization-only fidelity for normalized V1 visual channels."""

    files = list_svc_files(Path(dataset_root))
    if tasks:
        task_set = set(int(task) for task in tasks)
        files = [info for info in files if info.task_id in task_set]
    if limit_files is not None:
        files = files[:limit_files]

    values: dict[str, list[np.ndarray]] = {
        "velocity": [],
        "altitude": [],
        "azimuth": [],
        "pressure": [],
    }
    for info in files:
        data = load_svc_file(info.path)
        stats = compute_normalization_stats(data)
        if len(data) >= 2:
            values["velocity"].append(
                normalize_values(compute_segment_velocities(data), stats.velocity)
            )
        values["altitude"].append(normalize_values(data.altitude, stats.altitude))
        values["azimuth"].append(normalize_values(data.azimuth, stats.azimuth))
        values["pressure"].append(normalize_values(data.pressure, stats.pressure))

    channel_results = {}
    for channel, arrays in values.items():
        joined = np.concatenate([array for array in arrays if array.size > 0])
        channel_results[channel] = _audit_normalized_values(channel, joined).__dict__

    return {
        "files_analyzed": len(files),
        "tasks": sorted({info.task_id for info in files}),
        "quantization_model": (
            "For RGB channels this audit applies the V1 mapping channel = 30 + 190 * "
            "normalized_value, rounds to uint8, and reconstructs approximately. "
            "Pressure is audited as normalized scalar quantization only; rasterized "
            "line-width overlap cannot be perfectly recovered from PNG images."
        ),
        "channels": channel_results,
        "limitations": [
            "This audit estimates mathematical 8-bit quantization error before rasterization.",
            "It does not claim perfect recovery from PNG pixels.",
            "Additional losses may be caused by antialiasing, stroke overlap, and line rasterization.",
        ],
    }


def _audit_normalized_values(channel: str, values: np.ndarray) -> EncodingFidelityResult:
    if values.size == 0:
        values = np.zeros(1, dtype=float)
    clipped = np.clip(values.astype(float), 0.0, 1.0)
    encoded = np.rint(30.0 + 190.0 * clipped).astype(np.uint8)
    reconstructed = np.clip((encoded.astype(float) - 30.0) / 190.0, 0.0, 1.0)
    error = reconstructed - clipped
    return EncodingFidelityResult(
        channel=channel,
        mae=float(np.mean(np.abs(error))),
        rmse=float(np.sqrt(np.mean(error * error))),
        max_error=float(np.max(np.abs(error))),
        unique_levels=int(len(np.unique(encoded))),
        collapsed_level_percent=float(1.0 - (len(np.unique(encoded)) / max(len(encoded), 1))),
        entropy_before=_entropy(np.rint(clipped * 255).astype(int)),
        entropy_after=_entropy(encoded.astype(int)),
        n_values=int(len(clipped)),
    )


def _entropy(values: np.ndarray) -> float:
    counts = np.bincount(values.astype(int), minlength=256).astype(float)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))
