"""Occlusion sensitivity for ResNet-18 Minimap V2 inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from pdhms.xai.integrated_gradients import white_baseline_like


@dataclass(frozen=True)
class OcclusionResult:
    """Occlusion sensitivity map and summary diagnostics."""

    importance_map: np.ndarray
    target_class: int
    original_probability: float
    largest_probability_drop: float
    mean_probability_drop: float
    top_regions: list[dict[str, float]]


def _positions(size: int, window: int, stride: int) -> list[int]:
    positions = list(range(0, max(size - window + 1, 1), stride))
    last = max(size - window, 0)
    if positions[-1] != last:
        positions.append(last)
    return positions


def occlusion_sensitivity(
    model: nn.Module,
    input_tensor: torch.Tensor,
    *,
    target_class: int,
    window: int = 32,
    stride: int = 16,
    batch_size: int = 32,
) -> OcclusionResult:
    """Measure target probability drop after white-window occlusion."""

    if input_tensor.shape[0] != 1:
        raise ValueError("Occlusion sensitivity expects a single input tensor.")
    model.eval()
    _, _, height, width = input_tensor.shape
    y_positions = _positions(height, window, stride)
    x_positions = _positions(width, window, stride)
    baseline = white_baseline_like(input_tensor)
    fill = baseline[:, :, :window, :window]

    with torch.no_grad():
        original_probability = float(torch.softmax(model(input_tensor), dim=1)[0, target_class].detach().cpu())

    maps = torch.zeros((height, width), dtype=torch.float32, device=input_tensor.device)
    counts = torch.zeros((height, width), dtype=torch.float32, device=input_tensor.device)
    drops: list[tuple[float, int, int]] = []
    batch: list[torch.Tensor] = []
    coords: list[tuple[int, int]] = []

    def flush() -> None:
        if not batch:
            return
        occluded = torch.cat(batch, dim=0)
        with torch.no_grad():
            probabilities = torch.softmax(model(occluded), dim=1)[:, target_class].detach().cpu().numpy()
        for probability, (y, x) in zip(probabilities, coords, strict=True):
            drop = original_probability - float(probability)
            maps[y : y + window, x : x + window] += drop
            counts[y : y + window, x : x + window] += 1.0
            drops.append((drop, y, x))
        batch.clear()
        coords.clear()

    for y in y_positions:
        for x in x_positions:
            modified = input_tensor.clone()
            modified[:, :, y : y + window, x : x + window] = fill[:, :, : modified.shape[2] - y, : modified.shape[3] - x]
            batch.append(modified)
            coords.append((y, x))
            if len(batch) >= batch_size:
                flush()
    flush()

    averaged = maps / torch.clamp(counts, min=1.0)
    drops_sorted = sorted(drops, key=lambda item: item[0], reverse=True)
    top_regions = [
        {"drop": float(drop), "y": float(y), "x": float(x), "window": float(window)}
        for drop, y, x in drops_sorted[:5]
    ]
    drop_values = np.asarray([drop for drop, _, _ in drops], dtype=np.float32)
    return OcclusionResult(
        importance_map=averaged.detach().cpu().numpy(),
        target_class=target_class,
        original_probability=original_probability,
        largest_probability_drop=float(drop_values.max()) if drop_values.size else 0.0,
        mean_probability_drop=float(drop_values.mean()) if drop_values.size else 0.0,
        top_regions=top_regions,
    )

