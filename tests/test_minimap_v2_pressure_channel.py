from __future__ import annotations

from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import RobustRange, TaskScalingProfile, encode_segments_v2


def test_red_channel_represents_pressure() -> None:
    low = _svc([[0, 0, 0, 1, 50, 50, 0], [1, 0, 10, 1, 50, 50, 0]])
    high = _svc([[0, 0, 0, 1, 50, 50, 100], [1, 0, 10, 1, 50, 50, 100]])
    profile = _profile()

    low_rgb = encode_segments_v2(low, profile).rgb[0]
    high_rgb = encode_segments_v2(high, profile).rgb[0]

    assert high_rgb[0] > low_rgb[0]
    assert high_rgb[1] == low_rgb[1]
    assert high_rgb[2] == low_rgb[2]


def test_pressure_does_not_control_stroke_width() -> None:
    low = _svc([[0, 0, 0, 1, 50, 50, 0], [10, 0, 10, 1, 50, 50, 0]])
    high = _svc([[0, 0, 0, 1, 50, 50, 100], [10, 0, 10, 1, 50, 50, 100]])
    profile = _profile()

    assert encode_segments_v2(low, profile).stroke_width[0] == encode_segments_v2(high, profile).stroke_width[0]


def _svc(rows: list[list[float]]) -> SVCData:
    return SVCData(path=Path("synthetic.svc"), points=np.asarray(rows, dtype=np.float64))


def _profile() -> TaskScalingProfile:
    return TaskScalingProfile(1, RobustRange(0.0, 1.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), 1, 1, 2, 0, "cpu")
