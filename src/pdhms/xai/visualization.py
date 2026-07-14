"""Visualization helpers for Minimap V2 XAI outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pdhms.utils.io import ensure_directory
from pdhms.xai.faithfulness import normalize_importance_map


def save_heatmap_png(importance: np.ndarray, path: Path, *, cmap: str = "magma") -> None:
    """Save a normalized heatmap PNG."""

    ensure_directory(path.parent)
    normalized = normalize_importance_map(importance)
    fig, axis = plt.subplots(figsize=(3, 3), dpi=120)
    axis.imshow(normalized, cmap=cmap, vmin=0, vmax=1)
    axis.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_overlay(
    image: Image.Image,
    importance: np.ndarray,
    path: Path,
    *,
    size: tuple[int, int],
    alpha: float = 0.45,
    cmap: str = "magma",
) -> None:
    """Save an attribution overlay on a resized copy of the original image."""

    ensure_directory(path.parent)
    base = image.convert("RGB").resize(size, resample=Image.Resampling.BILINEAR)
    normalized = normalize_importance_map(importance)
    heatmap = Image.fromarray((plt.get_cmap(cmap)(normalized)[:, :, :3] * 255).astype(np.uint8))
    heatmap = heatmap.resize(size, resample=Image.Resampling.BILINEAR)
    overlay = Image.blend(base, heatmap.convert("RGB"), alpha=alpha)
    overlay.save(path)


def save_channel_heatmaps(maps: dict[str, np.ndarray], output_prefix: Path) -> dict[str, str]:
    """Save Integrated Gradients channel heatmaps and return paths."""

    paths: dict[str, str] = {}
    for name, array in maps.items():
        path = output_prefix.with_name(f"{output_prefix.name}_{name}.png")
        save_heatmap_png(array, path, cmap="coolwarm" if name.startswith("attribution_") else "magma")
        paths[name] = str(path)
    return paths


def save_group_heatmap_figure(groups: dict[str, np.ndarray], path: Path, *, title: str) -> None:
    """Save a compact grid of group mean heatmaps."""

    ensure_directory(path.parent)
    labels = list(groups)
    if not labels:
        return
    cols = min(3, len(labels))
    rows = int(np.ceil(len(labels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), dpi=140)
    axes_array = np.asarray(axes).reshape(-1)
    for axis, label in zip(axes_array, labels, strict=False):
        axis.imshow(normalize_importance_map(groups[label]), cmap="magma", vmin=0, vmax=1)
        axis.set_title(label)
        axis.axis("off")
    for axis in axes_array[len(labels) :]:
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_bar_figure(rows: list[dict[str, object]], path: Path, *, x_key: str, y_keys: list[str], title: str) -> None:
    """Save a grouped bar chart for summary tables."""

    ensure_directory(path.parent)
    if not rows:
        return
    labels = [str(row[x_key]) for row in rows]
    x = np.arange(len(labels))
    width = 0.8 / max(len(y_keys), 1)
    fig, axis = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4), dpi=140)
    for index, key in enumerate(y_keys):
        values = [float(row.get(key, 0.0)) for row in rows]
        axis.bar(x + index * width, values, width=width, label=key)
    axis.set_xticks(x + width * (len(y_keys) - 1) / 2, labels=labels, rotation=30, ha="right")
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_representative_examples(examples: list[dict[str, object]], path: Path) -> None:
    """Save a grid of representative XAI examples."""

    ensure_directory(path.parent)
    if not examples:
        return
    cols = 4
    rows = len(examples)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.0), dpi=130)
    axes_array = np.asarray(axes)
    if axes_array.ndim == 1:
        axes_array = axes_array.reshape(1, -1)
    titles = ["Original", "Grad-CAM", "IG", "Occlusion"]
    for row_index, example in enumerate(examples):
        image = Image.open(str(example["image_path"])).convert("RGB")
        gradcam = np.load(str(example["gradcam_path"]))
        ig = np.load(str(example["ig_abs_path"]))
        occlusion = np.load(str(example["occlusion_path"]))
        panels = [np.asarray(image), gradcam, ig, occlusion]
        for col_index, panel in enumerate(panels):
            axis = axes_array[row_index, col_index]
            if col_index == 0:
                axis.imshow(panel)
            else:
                axis.imshow(normalize_importance_map(panel), cmap="magma", vmin=0, vmax=1)
            if row_index == 0:
                axis.set_title(titles[col_index])
            axis.axis("off")
        axes_array[row_index, 0].set_ylabel(
            f"{example['case_type']} S{example['subject_id']} T{example['task_id']}\n"
            f"p={float(example['predicted_probability']):.3f}",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

