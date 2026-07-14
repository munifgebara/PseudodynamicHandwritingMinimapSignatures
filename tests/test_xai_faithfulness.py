"""Faithfulness metric tests."""

import numpy as np
import torch
from torch import nn

from pdhms.xai.faithfulness import deletion_insertion_auc, normalize_importance_map


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_deletion_insertion_metrics_are_computed() -> None:
    model = TinyModel()
    image = torch.rand(1, 3, 16, 16)
    importance = np.random.default_rng(1).random((16, 16), dtype=np.float32)

    result = deletion_insertion_auc(model, image, importance, target_class=1, grid=4)

    assert 0.0 <= result.deletion_auc <= 1.0
    assert 0.0 <= result.insertion_auc <= 1.0
    assert isinstance(result.largest_probability_drop, float)


def test_importance_normalization_handles_constant_map() -> None:
    normalized = normalize_importance_map(np.ones((4, 4), dtype=np.float32))

    assert np.all(normalized == 0.0)

