from __future__ import annotations

import numpy as np
from torch import nn

from pdhms.ml.minimap_v2_resnet18 import class_weights_from_labels, set_trainable_phase, trainable_layer_names


class TinyResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Linear(2, 2)
        self.bn1 = nn.BatchNorm1d(2)
        self.layer1 = nn.Linear(2, 2)
        self.layer2 = nn.Linear(2, 2)
        self.layer3 = nn.Linear(2, 2)
        self.layer4 = nn.Linear(2, 2)
        self.fc = nn.Sequential(nn.Dropout(0.30), nn.Linear(2, 2))


def test_two_phase_trainable_layers_are_fixed() -> None:
    model = TinyResNet()
    set_trainable_phase(model, "head")
    assert all(name.startswith("fc.") for name in trainable_layer_names(model))

    set_trainable_phase(model, "finetune")
    names = trainable_layer_names(model)
    assert all(name.startswith(("layer4.", "fc.")) for name in names)
    assert not any(name.startswith(("conv1.", "bn1.", "layer1.", "layer2.", "layer3.")) for name in names)


def test_class_weights_are_computed_from_training_labels_only() -> None:
    weights = class_weights_from_labels(["H", "H", "PD"])
    np.testing.assert_allclose(weights, np.asarray([0.75, 1.5], dtype=np.float32))
