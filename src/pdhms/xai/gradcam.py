"""Grad-CAM for fixed ResNet-18 Minimap V2 models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

TARGET_LAYER_NAME = "layer4[-1]"


@dataclass(frozen=True)
class GradCamResult:
    """Grad-CAM output for one target class."""

    heatmap: torch.Tensor
    target_class: int
    target_layer: str = TARGET_LAYER_NAME


def resnet18_target_layer(model: nn.Module) -> nn.Module:
    """Return the fixed target layer used by the XAI protocol."""

    return model.layer4[-1]


def normalize_heatmap(heatmap: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalize each heatmap in a batch to [0, 1]."""

    if heatmap.ndim == 2:
        heatmap = heatmap.unsqueeze(0)
    flat = heatmap.flatten(start_dim=1)
    minimum = flat.min(dim=1).values.view(-1, 1, 1)
    maximum = flat.max(dim=1).values.view(-1, 1, 1)
    return (heatmap - minimum) / (maximum - minimum + eps)


def gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    *,
    target_class: int,
    output_size: tuple[int, int] = (224, 224),
) -> GradCamResult:
    """Compute Grad-CAM for one input tensor and target class."""

    model.eval()
    target_layer = resnet18_target_layer(model)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_: nn.Module, __: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        activations.append(output)

    def backward_hook(
        _: nn.Module,
        __: tuple[torch.Tensor, ...],
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        score = logits[:, target_class].sum()
        score.backward()
        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")
        activation = activations[-1]
        gradient = gradients[-1]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1)
        cam = F.relu(cam)
        cam = F.interpolate(cam.unsqueeze(1), size=output_size, mode="bilinear", align_corners=False).squeeze(1)
        cam = normalize_heatmap(cam)
        return GradCamResult(heatmap=cam.detach().cpu().squeeze(0), target_class=target_class)
    finally:
        forward_handle.remove()
        backward_handle.remove()

