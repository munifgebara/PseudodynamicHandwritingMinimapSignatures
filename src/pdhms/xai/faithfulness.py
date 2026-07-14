"""Quantitative XAI faithfulness and foreground-attribution metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch
from torch import nn

from pdhms.xai.integrated_gradients import white_baseline_like


@dataclass(frozen=True)
class FaithfulnessResult:
    """Deletion and insertion metric output."""

    deletion_auc: float
    insertion_auc: float
    initial_probability: float
    final_probability: float
    largest_probability_drop: float


def normalize_importance_map(importance: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize an arbitrary importance map to [0, 1]."""

    array = np.asarray(importance, dtype=np.float32)
    minimum = float(np.nanmin(array))
    maximum = float(np.nanmax(array))
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum - minimum <= eps:
        return np.zeros_like(array, dtype=np.float32)
    return ((array - minimum) / (maximum - minimum + eps)).astype(np.float32)


def visual_foreground_masks(image: Image.Image, size: tuple[int, int]) -> dict[str, np.ndarray]:
    """Detect foreground, colored strokes, and visual pen-up pixels from PNG only."""

    rgb = image.convert("RGB")
    if rgb.size != size:
        rgb = rgb.resize(size, resample=Image.Resampling.NEAREST)
    array = np.asarray(rgb, dtype=np.uint8)
    foreground = np.any(array < 250, axis=2)
    channel_span = array.max(axis=2).astype(np.int16) - array.min(axis=2).astype(np.int16)
    intensity = array.mean(axis=2)
    pen_up = foreground & (channel_span <= 8) & (intensity >= 180) & (intensity < 250)
    colored = foreground & ~pen_up
    background = ~foreground
    return {
        "foreground": foreground,
        "background": background,
        "colored_stroke": colored,
        "pen_up": pen_up,
    }


def foreground_attribution_metrics(importance: np.ndarray, image: Image.Image) -> dict[str, float | bool]:
    """Compute how much attribution lies on foreground, background, colored strokes, and pen-up."""

    values = np.abs(np.asarray(importance, dtype=np.float32))
    masks = visual_foreground_masks(image, size=(values.shape[1], values.shape[0]))
    total = float(values.sum())
    if total <= 0:
        ratios = {
            "foreground_attribution_ratio": 0.0,
            "background_attribution_ratio": 0.0,
            "colored_stroke_attribution_ratio": 0.0,
            "pen_up_attribution_ratio": 0.0,
        }
    else:
        ratios = {
            "foreground_attribution_ratio": float(values[masks["foreground"]].sum() / total),
            "background_attribution_ratio": float(values[masks["background"]].sum() / total),
            "colored_stroke_attribution_ratio": float(values[masks["colored_stroke"]].sum() / total),
            "pen_up_attribution_ratio": float(values[masks["pen_up"]].sum() / total),
        }
    ratios["background_warning"] = bool(ratios["background_attribution_ratio"] > 0.50)
    ratios["mean_distance_top10_to_foreground"] = mean_distance_top_attribution_to_foreground(values, masks["foreground"])
    return ratios


def mean_distance_top_attribution_to_foreground(values: np.ndarray, foreground: np.ndarray) -> float:
    """Return mean distance from top-10% attribution pixels to foreground."""

    if not np.any(foreground) or values.size == 0:
        return 0.0
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        return 0.0
    threshold = np.quantile(values, 0.90)
    top = values >= threshold
    if not np.any(top):
        return 0.0
    distances = distance_transform_edt(~foreground)
    return float(distances[top].mean())


def _region_scores(importance: np.ndarray, grid: int) -> list[tuple[float, int, int, int, int]]:
    height, width = importance.shape
    regions: list[tuple[float, int, int, int, int]] = []
    for gy in range(grid):
        y0 = int(round(gy * height / grid))
        y1 = int(round((gy + 1) * height / grid))
        for gx in range(grid):
            x0 = int(round(gx * width / grid))
            x1 = int(round((gx + 1) * width / grid))
            score = float(np.mean(importance[y0:y1, x0:x1]))
            regions.append((score, y0, y1, x0, x1))
    return sorted(regions, key=lambda item: item[0], reverse=True)


def deletion_insertion_auc(
    model: nn.Module,
    input_tensor: torch.Tensor,
    importance: np.ndarray,
    *,
    target_class: int,
    grid: int = 16,
    batch_size: int = 16,
) -> FaithfulnessResult:
    """Run block-wise deletion and insertion tests for one importance map."""

    model.eval()
    normalized = normalize_importance_map(importance)
    regions = _region_scores(normalized, grid=grid)
    fractions = np.linspace(0.0, 1.0, 11)
    baseline = white_baseline_like(input_tensor)
    deletion_images: list[torch.Tensor] = []
    insertion_images: list[torch.Tensor] = []

    with torch.no_grad():
        initial_probability = float(torch.softmax(model(input_tensor), dim=1)[0, target_class].detach().cpu())
        for fraction in fractions:
            n_regions = int(round(fraction * len(regions)))
            selected = regions[:n_regions]
            deleted = input_tensor.clone()
            inserted = baseline.clone()
            for _, y0, y1, x0, x1 in selected:
                deleted[:, :, y0:y1, x0:x1] = baseline[:, :, y0:y1, x0:x1]
                inserted[:, :, y0:y1, x0:x1] = input_tensor[:, :, y0:y1, x0:x1]
            deletion_images.append(deleted)
            insertion_images.append(inserted)
        deletion_probs = batched_probabilities(model, deletion_images, target_class=target_class, batch_size=batch_size)
        insertion_probs = batched_probabilities(model, insertion_images, target_class=target_class, batch_size=batch_size)
    deletion_auc = float(np.trapezoid(deletion_probs, fractions))
    insertion_auc = float(np.trapezoid(insertion_probs, fractions))
    return FaithfulnessResult(
        deletion_auc=deletion_auc,
        insertion_auc=insertion_auc,
        initial_probability=initial_probability,
        final_probability=float(deletion_probs[-1]),
        largest_probability_drop=float(initial_probability - min(deletion_probs)),
    )


def batched_probabilities(
    model: nn.Module,
    images: list[torch.Tensor],
    *,
    target_class: int,
    batch_size: int,
) -> list[float]:
    """Evaluate target probabilities for a list of tensors in batches."""

    probabilities: list[float] = []
    for start in range(0, len(images), batch_size):
        batch = torch.cat(images[start : start + batch_size], dim=0)
        output = torch.softmax(model(batch), dim=1)[:, target_class].detach().cpu().numpy()
        probabilities.extend(float(value) for value in output)
    return probabilities


def bootstrap_subject_ci(
    rows: list[dict[str, object]],
    *,
    value_key: str,
    subject_key: str = "subject_id",
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap the mean of a value using subject-level resampling."""

    if not rows:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    by_subject: dict[str, list[float]] = {}
    for row in rows:
        by_subject.setdefault(str(row[subject_key]), []).append(float(row[value_key]))
    subjects = np.asarray(sorted(by_subject))
    subject_values = np.asarray([np.mean(by_subject[subject]) for subject in subjects], dtype=np.float64)
    estimate = float(subject_values.mean())
    samples = []
    for _ in range(n_resamples):
        indices = rng.integers(0, len(subject_values), len(subject_values))
        samples.append(float(subject_values[indices].mean()))
    low, high = np.percentile(samples, [2.5, 97.5])
    return estimate, float(low), float(high)
