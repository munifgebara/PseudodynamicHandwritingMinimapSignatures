"""Semantic RGB channel tests."""

import torch

from pdhms.xai.integrated_gradients import CHANNEL_NAMES, relative_channel_importance


def test_channel_names_preserve_minimap_semantics() -> None:
    assert CHANNEL_NAMES == ("pressure_R", "altitude_G", "azimuth_B")


def test_channel_importance_is_normalized() -> None:
    attribution = torch.ones(3, 2, 2)

    values = relative_channel_importance(attribution)

    assert all(abs(value - 1 / 3) < 1e-6 for value in values.values())

