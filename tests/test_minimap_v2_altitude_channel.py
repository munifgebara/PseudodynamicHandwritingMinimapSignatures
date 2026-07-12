from __future__ import annotations

from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import RobustRange, TaskScalingProfile, encode_segments_v2


def test_green_channel_represents_altitude() -> None:
    low = _svc([[0, 0, 0, 1, 50, 0, 50], [1, 0, 10, 1, 50, 0, 50]])
    high = _svc([[0, 0, 0, 1, 50, 100, 50], [1, 0, 10, 1, 50, 100, 50]])
    profile = _profile()

    assert encode_segments_v2(high, profile).rgb[0][1] > encode_segments_v2(low, profile).rgb[0][1]


def _svc(rows: list[list[float]]) -> SVCData:
    return SVCData(path=Path("synthetic.svc"), points=np.asarray(rows, dtype=np.float64))


def _profile() -> TaskScalingProfile:
    return TaskScalingProfile(1, RobustRange(0.0, 1.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), 1, 1, 2, 0, "cpu")
