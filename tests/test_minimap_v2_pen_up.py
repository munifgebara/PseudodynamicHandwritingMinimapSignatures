from __future__ import annotations

from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import RobustRange, TaskScalingProfile, render_minimap_v2_image


def test_pen_up_segment_is_not_surface_but_keeps_width_encoding() -> None:
    data = SVCData(
        path=Path("synthetic.svc"),
        points=np.asarray([[0, 0, 0, 0, 50, 50, 0], [50, 0, 100, 0, 50, 50, 0]], dtype=np.float64),
    )
    image, encoding = render_minimap_v2_image(data, _profile())

    assert image.size == (512, 512)
    assert not bool(encoding.is_surface[0])
    assert 1 <= int(encoding.stroke_width[0]) <= 8


def _profile() -> TaskScalingProfile:
    return TaskScalingProfile(1, RobustRange(0.0, 1.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), 1, 1, 0, 0, "cpu")
