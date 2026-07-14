"""Integrated Gradients unit tests."""

import torch
from torch import nn

from pdhms.xai.integrated_gradients import integrated_gradients, relative_channel_importance, white_baseline_like


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_integrated_gradients_white_baseline_and_channels() -> None:
    model = TinyModel()
    image = torch.rand(1, 3, 8, 8)

    result = integrated_gradients(model, image, target_class=1, steps=4, internal_batch_size=2)
    baseline = white_baseline_like(image)

    assert baseline.shape == image.shape
    assert result.attribution.shape == (3, 8, 8)
    assert isinstance(result.convergence_delta, float)
    assert set(result.channel_importance) == {"pressure_R", "altitude_G", "azimuth_B"}
    assert abs(sum(result.channel_importance.values()) - 1.0) < 1e-6


def test_relative_channel_importance_names_semantic_channels() -> None:
    attribution = torch.zeros(3, 4, 4)
    attribution[0] = 2.0
    attribution[1] = 1.0

    values = relative_channel_importance(attribution)

    assert values["pressure_R"] > values["altitude_G"] > values["azimuth_B"]

