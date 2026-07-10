"""Export PaHaW data for the animated HTML handwriting viewer."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pdhms.pahaw.dataset_index import (
    SVCFileInfo,
    group_svc_files_by_subject,
    list_task_ids,
    select_svc_files,
)
from pdhms.pahaw.metadata_loader import SubjectMetadata, load_subject_metadata
from pdhms.pahaw.svc_loader import SVCData, load_svc_file
from pdhms.preprocessing.kinematics import compute_point_velocities
from pdhms.preprocessing.normalization import ValueRange, normalize_values

VIEWER_DATA_VERSION = "viewer-data-v1"
VIEWER_COLUMNS = [
    "x",
    "y",
    "timestamp",
    "relative_time_ms",
    "state",
    "azimuth",
    "altitude",
    "pressure",
    "velocity",
    "x_norm",
    "y_norm",
    "velocity_norm",
    "pressure_norm",
    "azimuth_norm",
    "altitude_norm",
]


@dataclass(frozen=True)
class ViewerExportResult:
    """Summary of a viewer data export run."""

    index_path: Path
    subject_paths: list[Path]
    subjects_count: int
    tasks: list[int]


def export_viewer_data(
    dataset_root: Path,
    output_dir: Path,
    *,
    subjects: list[str] | None = None,
    tasks: list[int] | None = None,
    limit_subjects: int | None = None,
    overwrite: bool = False,
) -> ViewerExportResult:
    """Export multilevel PaHaW JSON data for the animated viewer."""

    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    subject_output_dir = output_dir / "subjects"
    output_dir.mkdir(parents=True, exist_ok=True)
    subject_output_dir.mkdir(parents=True, exist_ok=True)

    files = select_svc_files(dataset_root, subjects=subjects, tasks=tasks)
    grouped_files = group_svc_files_by_subject(files)
    subject_ids = sorted(grouped_files)
    if limit_subjects is not None:
        subject_ids = subject_ids[:limit_subjects]

    selected_files = [
        info
        for subject_id in subject_ids
        for info in grouped_files[subject_id].values()
    ]
    selected_task_ids = sorted(tasks) if tasks is not None else list_task_ids(selected_files)
    metadata_by_subject = load_subject_metadata(dataset_root)
    index_path = output_dir / "index.json"
    if index_path.exists() and not overwrite:
        raise FileExistsError(f"{index_path} already exists. Use --overwrite to replace it.")

    subject_entries: list[dict[str, Any]] = []
    subject_paths: list[Path] = []
    for subject_id in subject_ids:
        metadata = _metadata_or_default(subject_id, metadata_by_subject)
        relative_json_path = Path("subjects") / f"subject_{subject_id}.json"
        subject_path = output_dir / relative_json_path
        if subject_path.exists() and not overwrite:
            raise FileExistsError(
                f"{subject_path} already exists. Use --overwrite to replace it."
            )

        subject_payload = build_subject_payload(
            dataset_root=dataset_root,
            subject_id=subject_id,
            task_ids=selected_task_ids,
            task_files=grouped_files[subject_id],
            metadata=metadata,
        )
        _write_json(subject_path, subject_payload)
        subject_paths.append(subject_path)

        subject_entry = metadata.to_viewer_dict()
        subject_entry["json_path"] = relative_json_path.as_posix()
        subject_entries.append(subject_entry)

    index_payload = {
        "dataset": "PaHaW",
        "version": VIEWER_DATA_VERSION,
        "subjects_count": len(subject_entries),
        "tasks": selected_task_ids,
        "subjects": subject_entries,
    }
    _write_json(index_path, index_payload)

    return ViewerExportResult(
        index_path=index_path,
        subject_paths=subject_paths,
        subjects_count=len(subject_entries),
        tasks=selected_task_ids,
    )


def build_subject_payload(
    *,
    dataset_root: Path,
    subject_id: str,
    task_ids: list[int],
    task_files: dict[int, SVCFileInfo],
    metadata: SubjectMetadata,
) -> dict[str, Any]:
    """Build one subject JSON payload."""

    tasks_payload: dict[str, Any] = {}
    for task_id in task_ids:
        info = task_files.get(task_id)
        if info is None:
            tasks_payload[str(task_id)] = {"task_id": task_id, "available": False}
            continue
        data = load_svc_file(info.path)
        tasks_payload[str(task_id)] = build_task_payload(
            dataset_root=dataset_root,
            info=info,
            data=data,
        )

    return {
        "subject": metadata.to_viewer_dict(),
        "tasks": tasks_payload,
    }


def build_task_payload(
    *,
    dataset_root: Path,
    info: SVCFileInfo,
    data: SVCData,
) -> dict[str, Any]:
    """Build one task JSON payload from loaded SVC data."""

    velocities = compute_point_velocities(data)
    relative_time = _relative_time(data.timestamp)
    x_norm = _normalize_column(data.x)
    y_norm = _normalize_column(data.y)
    velocity_norm = _normalize_column(velocities)
    pressure_norm = _normalize_column(data.pressure)
    azimuth_norm = _normalize_column(data.azimuth)
    altitude_norm = _normalize_column(data.altitude)

    points = _build_points(
        data=data,
        relative_time=relative_time,
        velocities=velocities,
        x_norm=x_norm,
        y_norm=y_norm,
        velocity_norm=velocity_norm,
        pressure_norm=pressure_norm,
        azimuth_norm=azimuth_norm,
        altitude_norm=altitude_norm,
    )

    return {
        "task_id": info.task_id,
        "available": True,
        "source_file": _relative_source_path(dataset_root, info.path),
        "point_count": len(data),
        "duration_ms": _duration_ms(relative_time),
        "bounds": _bounds(data),
        "stats": _stats(data, velocities),
        "columns": VIEWER_COLUMNS,
        "points": points,
    }


def _metadata_or_default(
    subject_id: str,
    metadata_by_subject: dict[str, SubjectMetadata],
) -> SubjectMetadata:
    return metadata_by_subject.get(subject_id, SubjectMetadata(subject_id=subject_id))


def _relative_time(timestamp: NDArray[np.float64]) -> NDArray[np.float64]:
    if timestamp.size == 0:
        return np.empty(0, dtype=np.float64)
    return timestamp - float(timestamp[0])


def _duration_ms(relative_time: NDArray[np.float64]) -> int | float:
    if relative_time.size == 0:
        return 0
    return _clean_number(float(np.max(relative_time)))


def _normalize_column(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return normalize_values(values, ValueRange.from_values(values))


def _build_points(
    *,
    data: SVCData,
    relative_time: NDArray[np.float64],
    velocities: NDArray[np.float64],
    x_norm: NDArray[np.float64],
    y_norm: NDArray[np.float64],
    velocity_norm: NDArray[np.float64],
    pressure_norm: NDArray[np.float64],
    azimuth_norm: NDArray[np.float64],
    altitude_norm: NDArray[np.float64],
) -> list[list[int | float]]:
    rows: list[list[int | float]] = []
    for index in range(len(data)):
        rows.append(
            [
                _clean_number(data.x[index]),
                _clean_number(data.y[index]),
                _clean_number(data.timestamp[index]),
                _clean_number(relative_time[index]),
                _clean_number(data.state[index]),
                _clean_number(data.azimuth[index]),
                _clean_number(data.altitude[index]),
                _clean_number(data.pressure[index]),
                _round_float(velocities[index]),
                _round_float(x_norm[index]),
                _round_float(y_norm[index]),
                _round_float(velocity_norm[index]),
                _round_float(pressure_norm[index]),
                _round_float(azimuth_norm[index]),
                _round_float(altitude_norm[index]),
            ]
        )
    return rows


def _bounds(data: SVCData) -> dict[str, int | float | None]:
    return {
        "min_x": _array_min(data.x),
        "max_x": _array_max(data.x),
        "min_y": _array_min(data.y),
        "max_y": _array_max(data.y),
    }


def _stats(data: SVCData, velocities: NDArray[np.float64]) -> dict[str, int | float | None]:
    return {
        "velocity_min": _array_min(velocities),
        "velocity_max": _array_max(velocities),
        "pressure_min": _array_min(data.pressure),
        "pressure_max": _array_max(data.pressure),
        "azimuth_min": _array_min(data.azimuth),
        "azimuth_max": _array_max(data.azimuth),
        "altitude_min": _array_min(data.altitude),
        "altitude_max": _array_max(data.altitude),
        "surface_points": int(np.count_nonzero(data.state > 0)),
        "air_points": int(np.count_nonzero(data.state <= 0)),
    }


def _array_min(values: NDArray[np.float64]) -> int | float | None:
    if values.size == 0:
        return None
    return _clean_number(float(np.min(values)))


def _array_max(values: NDArray[np.float64]) -> int | float | None:
    if values.size == 0:
        return None
    return _clean_number(float(np.max(values)))


def _relative_source_path(dataset_root: Path, source_path: Path) -> str:
    try:
        return source_path.relative_to(dataset_root).as_posix()
    except ValueError:
        return source_path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=True, separators=(",", ":"))


def _clean_number(value: Any) -> int | float:
    numeric_value = float(value)
    if numeric_value.is_integer():
        return int(numeric_value)
    return _round_float(numeric_value)


def _round_float(value: Any) -> float:
    return round(float(value), 6)
