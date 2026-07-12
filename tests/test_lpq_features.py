import numpy as np

from pdhms.features.texture_descriptors import extract_descriptor_block


def synthetic_rgb() -> np.ndarray:
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    image[16:48, 12:18, 0] = 120
    image[20:26, 10:52, 1] = 90
    image[34:44, 20:50, 2] = 150
    return image


def test_lpq_features_are_finite_and_normalized_by_window() -> None:
    result = extract_descriptor_block(synthetic_rgb(), "lpq")

    assert result.status == "completed"
    assert result.values.size == 768
    assert np.all(np.isfinite(result.values))
    assert np.isclose(result.values[:256].sum(), 1.0)
