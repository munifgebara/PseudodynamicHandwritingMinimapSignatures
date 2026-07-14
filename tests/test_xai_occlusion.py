"""Occlusion sensitivity unit tests."""

import torch
from torch import nn

from pdhms.xai.occlusion_sensitivity import occlusion_sensitivity


class TinyConv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).flatten(1))


def test_occlusion_map_shape_and_metadata() -> None:
    model = TinyConv()
    image = torch.rand(1, 3, 32, 32)

    result = occlusion_sensitivity(model, image, target_class=1, window=16, stride=16, batch_size=2)

    assert result.importance_map.shape == (32, 32)
    assert isinstance(result.largest_probability_drop, float)
    assert len(result.top_regions) <= 5

