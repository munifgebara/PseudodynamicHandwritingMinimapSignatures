"""Integrated Gradients for direct RGB Minimap V2 models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CHANNEL_NAMES = ("pressure_R", "altitude_G", "azimuth_B")


@dataclass(frozen=True)
class IntegratedGradientsResult:
    """Integrated Gradients attribution and diagnostics."""

    attribution: torch.Tensor
    target_class: int
    steps: int
    convergence_delta: float
    channel_importance: dict[str, float]


def white_baseline_like(input_tensor: torch.Tensor) -> torch.Tensor:
    """Create the normalized white-canvas baseline for Minimap V2 inputs."""

    mean = torch.tensor(IMAGENET_MEAN, dtype=input_tensor.dtype, device=input_tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=input_tensor.dtype, device=input_tensor.device).view(1, 3, 1, 1)
    return (torch.ones_like(input_tensor) - mean) / std


def relative_channel_importance(attribution: torch.Tensor) -> dict[str, float]:
    """Return normalized absolute attribution per semantic RGB channel."""

    values = attribution.detach().abs().flatten(start_dim=1).sum(dim=1).cpu().numpy()
    total = float(values.sum())
    if total <= 0:
        return {name: 0.0 for name in CHANNEL_NAMES}
    return {name: float(value / total) for name, value in zip(CHANNEL_NAMES, values, strict=True)}


def integrated_gradients(
    model: nn.Module,
    input_tensor: torch.Tensor,
    *,
    target_class: int,
    steps: int = 64,
    internal_batch_size: int = 16,
) -> IntegratedGradientsResult:
    """Compute Integrated Gradients for one input and target class."""

    if input_tensor.shape[0] != 1:
        raise ValueError("Integrated Gradients expects a single input tensor.")
    model.eval()
    baseline = white_baseline_like(input_tensor)
    delta = input_tensor - baseline
    accumulated = torch.zeros_like(input_tensor)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, dtype=input_tensor.dtype, device=input_tensor.device)

    for start in range(0, steps, internal_batch_size):
        batch_alphas = alphas[start : start + internal_batch_size].view(-1, 1, 1, 1)
        scaled = baseline + batch_alphas * delta
        scaled.requires_grad_(True)
        logits = model(scaled)
        score = logits[:, target_class].sum()
        gradients = torch.autograd.grad(score, scaled)[0]
        accumulated += gradients.sum(dim=0, keepdim=True)

    attribution = delta * accumulated / float(steps)
    with torch.no_grad():
        output_delta = model(input_tensor)[:, target_class] - model(baseline)[:, target_class]
    attribution_sum = attribution.sum()
    convergence_delta = float(torch.abs(attribution_sum - output_delta.squeeze()).detach().cpu())
    channel_importance = relative_channel_importance(attribution.squeeze(0))
    return IntegratedGradientsResult(
        attribution=attribution.detach().cpu().squeeze(0),
        target_class=target_class,
        steps=steps,
        convergence_delta=convergence_delta,
        channel_importance=channel_importance,
    )


def attribution_maps(attribution: torch.Tensor) -> dict[str, np.ndarray]:
    """Build channel, absolute, positive, and negative attribution maps."""

    array = attribution.detach().cpu().numpy()
    absolute = np.abs(array).sum(axis=0)
    positive = np.clip(array, a_min=0.0, a_max=None).sum(axis=0)
    negative = np.abs(np.clip(array, a_min=None, a_max=0.0)).sum(axis=0)
    return {
        "attribution_R": array[0],
        "attribution_G": array[1],
        "attribution_B": array[2],
        "absolute": absolute,
        "positive": positive,
        "negative": negative,
    }

