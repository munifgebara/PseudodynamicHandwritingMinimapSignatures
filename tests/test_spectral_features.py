from pathlib import Path

import numpy as np

from pdhms.features.dynamic_features import extract_dynamic_features
from pdhms.pahaw.svc_loader import SVCData


def test_spectral_features_are_finite_for_short_signal() -> None:
    points = []
    for index in range(8):
        points.append([0, index, index * 10, 1, 0, 1, 10])
    data = SVCData(path=Path("synthetic.svc"), points=np.asarray(points, dtype=float))

    features, _ = extract_dynamic_features(data)

    assert np.isfinite(features["velocity_spectral_entropy"])
    assert np.isfinite(features["velocity_high_low_energy_ratio"])
