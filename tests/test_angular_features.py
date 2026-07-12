import numpy as np

from pdhms.features.dynamic_features import circular_mean, circular_std


def test_azimuth_mean_uses_circular_statistics() -> None:
    values = np.deg2rad([359, 1])

    mean = circular_mean(values)

    assert abs(mean) < 0.05 or abs(abs(mean) - 2 * np.pi) < 0.05


def test_circular_std_is_finite() -> None:
    assert np.isfinite(circular_std([0.0, 0.1, 0.2]))
