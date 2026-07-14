"""XAI sanity-check helpers."""

import torch
from torch import nn

from scripts.run_minimap_v2_resnet18_xai import randomize_module


def test_randomize_module_changes_parameters() -> None:
    layer = nn.Linear(4, 2)
    before = layer.weight.detach().clone()

    randomize_module(layer)

    assert not torch.equal(before, layer.weight.detach())

