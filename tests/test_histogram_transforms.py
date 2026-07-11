import numpy as np

from pdhms.features.histogram_transforms import normalize_histogram_features


def test_hellinger_normalization_is_finite_and_l2_normalized() -> None:
    features = np.array([1.0, 3.0, 0.0, 2.0])

    transformed = normalize_histogram_features(features, "hellinger")

    assert np.all(np.isfinite(transformed))
    assert np.isclose(np.linalg.norm(transformed), 1.0)


def test_zero_histogram_has_no_nan() -> None:
    transformed = normalize_histogram_features(np.zeros(4), "l2")

    assert np.all(np.isfinite(transformed))
    assert transformed.sum() == 0
