from pathlib import Path

import numpy as np

from pdhms.features.dynamic_features import acceleration_from_velocity, extract_dynamic_features
from pdhms.pahaw.svc_loader import SVCData


def test_acceleration_handles_repeated_timestamps() -> None:
    acceleration = acceleration_from_velocity([0, 10, 20], [0, 0, 10])

    assert np.isfinite(acceleration).all()


def test_temporal_features_are_finite() -> None:
    data = SVCData(
        path=Path("synthetic.svc"),
        points=np.array(
            [
                [0, 0, 0, 1, 0, 1, 10],
                [0, 1, 10, 1, 0, 1, 20],
                [0, 2, 30, 0, 0, 1, 0],
            ],
            dtype=float,
        ),
    )

    features, _ = extract_dynamic_features(data)

    assert features["duration_total_s"] == 0.03
    assert all(np.isfinite(value) for value in features.values())
