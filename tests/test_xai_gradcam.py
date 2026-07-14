"""Grad-CAM unit tests."""

import torch
from torch import nn

from pdhms.xai.gradcam import TARGET_LAYER_NAME, gradcam, resnet18_target_layer


class TinyCamModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer4 = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.layer4(x)
        return self.fc(self.pool(features).flatten(1))


def test_gradcam_uses_layer4_last_and_normalizes_heatmap() -> None:
    model = TinyCamModel()
    image = torch.rand(1, 3, 224, 224)

    result = gradcam(model, image, target_class=1)

    assert TARGET_LAYER_NAME == "layer4[-1]"
    assert resnet18_target_layer(model) is model.layer4[-1]
    assert result.heatmap.shape == (224, 224)
    assert float(result.heatmap.min()) >= 0.0
    assert float(result.heatmap.max()) <= 1.0

