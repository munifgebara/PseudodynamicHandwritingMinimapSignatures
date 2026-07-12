from __future__ import annotations

from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import RobustRange, TaskScalingProfile, encode_segments_v2


def test_p05_speed_maps_to_wide_and_p95_to_thin() -> None:
    profile = TaskScalingProfile(1, RobustRange(0.0, np.log1p(10.0)), RobustRange(0.0, 1.0), RobustRange(0.0, 1.0), RobustRange(0.0, 1.0), 1, 2, 2, 0, "cpu")
    data = SVCData(path=Path("synthetic.svc"), points=np.asarray([[0, 0, 0, 1, 0, 0, 0], [0, 0, 100, 1, 0, 0, 0], [10, 0, 101, 1, 0, 0, 0]], dtype=np.float64))
    encoding = encode_segments_v2(data, profile)

    assert int(encoding.stroke_width[0]) == 8
    assert int(encoding.stroke_width[1]) == 1
