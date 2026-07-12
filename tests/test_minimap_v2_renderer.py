from __future__ import annotations

from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import RobustRange, TaskScalingProfile, render_minimap_v2_image


def test_renderer_is_deterministic_and_background_is_white() -> None:
    data = SVCData(path=Path("synthetic.svc"), points=np.asarray([[0, 0, 0, 1, 0, 0, 0], [50, 50, 100, 1, 100, 100, 100]], dtype=np.float64))
    first, _ = render_minimap_v2_image(data, _profile())
    second, _ = render_minimap_v2_image(data, _profile())

    assert list(first.getdata()) == list(second.getdata())
    assert first.getpixel((0, 0)) == (255, 255, 255)


def _profile() -> TaskScalingProfile:
    return TaskScalingProfile(1, RobustRange(0.0, 1.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), RobustRange(0.0, 100.0), 1, 1, 2, 0, "cpu")
