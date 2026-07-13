from __future__ import annotations

from pathlib import Path

from torch import nn

import pdhms.ml.minimap_v2_resnet18 as module


class DummyResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer4 = nn.Linear(1, 1)
        self.fc = nn.Linear(512, 1000)

    def forward(self, x):  # type: ignore[no-untyped-def]
        return self.fc(x)


def test_imagenet1k_v1_weights_are_used_explicitly(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured = {}

    def fake_resnet18(*, weights):
        captured["weights"] = weights
        return DummyResNet()

    monkeypatch.setattr(module, "resnet18", fake_resnet18)
    model = module.create_resnet18_model()

    assert captured["weights"] is module.ResNet18_Weights.IMAGENET1K_V1
    assert isinstance(model.fc, nn.Sequential)
    assert isinstance(model.fc[0], nn.Dropout)
    assert model.fc[0].p == 0.30
    assert isinstance(model.fc[1], nn.Linear)
    assert model.fc[1].in_features == 512
    assert model.fc[1].out_features == 2


def test_default_weights_enum_is_not_used() -> None:
    source = Path("src/pdhms/ml/minimap_v2_resnet18.py").read_text(encoding="utf-8")
    assert "ResNet18_Weights.DEFAULT" not in source
