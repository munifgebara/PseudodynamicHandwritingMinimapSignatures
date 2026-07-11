"""I/O helpers for experiment artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np

from pdhms.utils.io import ensure_directory


def save_json(data: Any, path: Path) -> Path:
    """Save JSON data with stable formatting."""

    path = Path(path)
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, sort_keys=True, default=_json_default)
        file.write("\n")
    return path


def save_csv(rows: Sequence[dict[str, Any]], path: Path, *, fieldnames: Sequence[str] | None = None) -> Path:
    """Save a sequence of dictionaries as CSV."""

    path = Path(path)
    ensure_directory(path.parent)
    if fieldnames is None:
        fieldnames = _collect_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return path


def save_markdown(markdown: str, path: Path) -> Path:
    """Save a Markdown document."""

    path = Path(path)
    ensure_directory(path.parent)
    path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    return path


def save_joblib(data: Any, path: Path) -> Path:
    """Save a Python object with joblib."""

    path = Path(path)
    ensure_directory(path.parent)
    joblib.dump(data, path)
    return path


def save_confusion_matrix_figure(
    matrix: Sequence[Sequence[int]],
    *,
    labels: Sequence[str],
    title: str,
    path: Path,
) -> Path:
    """Save a confusion matrix heatmap as PNG."""

    path = Path(path)
    ensure_directory(path.parent)
    matrix_array = np.asarray(matrix, dtype=float)

    figure, axis = plt.subplots(figsize=(4.5, 4.0), dpi=150)
    image = axis.imshow(matrix_array, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(np.arange(len(labels)), labels=labels)
    axis.set_yticks(np.arange(len(labels)), labels=labels)

    threshold = matrix_array.max() / 2.0 if matrix_array.size else 0.0
    for row_index in range(matrix_array.shape[0]):
        for col_index in range(matrix_array.shape[1]):
            value = int(matrix_array[row_index, col_index])
            color = "white" if value > threshold else "black"
            axis.text(col_index, row_index, str(value), ha="center", va="center", color=color)

    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def save_bar_figure(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    ylabel: str,
    path: Path,
    rotation: int = 45,
) -> Path:
    """Save a simple bar chart as PNG."""

    path = Path(path)
    ensure_directory(path.parent)
    x = np.arange(len(labels))

    figure_width = max(7.0, min(18.0, 0.55 * len(labels)))
    figure, axis = plt.subplots(figsize=(figure_width, 4.5), dpi=150)
    axis.bar(x, values, color="#3b6ea8")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_xticks(x, labels=labels, rotation=rotation, ha="right")
    axis.set_ylim(0, max(1.0, max(values) * 1.1 if values else 1.0))
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def save_grouped_bar_figure(
    categories: Sequence[str],
    series: dict[str, Sequence[float]],
    *,
    title: str,
    ylabel: str,
    path: Path,
) -> Path:
    """Save a grouped bar chart as PNG."""

    path = Path(path)
    ensure_directory(path.parent)
    x = np.arange(len(categories))
    series_count = max(len(series), 1)
    width = 0.8 / series_count

    figure_width = max(8.0, min(18.0, 0.7 * len(categories)))
    figure, axis = plt.subplots(figsize=(figure_width, 4.8), dpi=150)
    for offset, (name, values) in enumerate(series.items()):
        axis.bar(x - 0.4 + width / 2 + offset * width, values, width, label=name)

    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_xticks(x, labels=categories, rotation=45, ha="right")
    axis.set_ylim(0, 1.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _collect_fieldnames(rows: Sequence[dict[str, Any]]) -> list[str]:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
