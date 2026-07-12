from __future__ import annotations

from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import (
    MinimapV2Config,
    RobustRange,
    TaskScalingProfile,
    compute_segment_speeds,
    encode_segments_v2,
)


def test_slow_speed_uses_larger_width_than_fast_speed() -> None:
    data = _svc([[0, 0, 0, 1, 50, 50, 50], [1, 0, 100, 1, 50, 50, 50], [101, 0, 101, 1, 50, 50, 50]])
    encoding = encode_segments_v2(data, _profile(speed_p05=0.0, speed_p95=np.log1p(100.0)))

    assert encoding.stroke_width[0] > encoding.stroke_width[1]
    assert encoding.stroke_width.min() >= 1
    assert encoding.stroke_width.max() <= 8


def test_zero_speed_maps_to_maximum_width() -> None:
    data = _svc([[0, 0, 0, 1, 50, 50, 50], [0, 0, 100, 1, 50, 50, 50]])
    encoding = encode_segments_v2(data, _profile())

    assert int(encoding.stroke_width[0]) == 8


def test_repeated_timestamp_does_not_create_nan_or_infinity() -> None:
    data = _svc([[0, 0, 0, 1, 50, 50, 50], [1, 0, 0, 1, 50, 50, 50], [2, 0, 1, 1, 50, 50, 50]])
    speeds, corrected = compute_segment_speeds(data)
    encoding = encode_segments_v2(data, _profile())

    assert corrected == 1
    assert np.isfinite(speeds).all()
    assert np.isfinite(encoding.normalized_speed).all()


def _svc(rows: list[list[float]]) -> SVCData:
    return SVCData(path=Path("synthetic.svc"), points=np.asarray(rows, dtype=np.float64))


def _profile(speed_p05: float = 0.0, speed_p95: float = 1.0) -> TaskScalingProfile:
    return TaskScalingProfile(
        task_id=1,
        speed_log=RobustRange(speed_p05, speed_p95),
        pressure=RobustRange(0.0, 100.0),
        altitude=RobustRange(0.0, 100.0),
        azimuth=RobustRange(0.0, 100.0),
        file_count=1,
        segment_count=1,
        pen_down_pressure_count=2,
        corrected_speed_segments=0,
        device_used="cpu",
    )
