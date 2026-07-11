import numpy as np

from pdhms.features.lbp_features import (
    extract_grayscale_lbp,
    extract_joint_rgb_lbp,
    extract_opponent_semantic_lbp,
    extract_rgb_channel_lbp,
    extract_rgb_multiscale_lbp,
    extract_rgb_spatial_grid_lbp,
)


def test_lbp_feature_dimensions_are_stable() -> None:
    rgb = np.full((32, 32, 3), 255, dtype=np.uint8)
    rgb[8:24, 8:24, 0] = 40
    rgb[10:22, 10:22, 1] = 120
    rgb[12:20, 12:20, 2] = 200

    assert extract_grayscale_lbp(rgb).shape == (10,)
    assert extract_rgb_channel_lbp(rgb).shape == (30,)
    assert extract_rgb_spatial_grid_lbp(rgb, grid_size=2).shape == (120,)
    assert extract_rgb_multiscale_lbp(rgb).shape == (84,)
    assert extract_opponent_semantic_lbp(rgb).shape == (90,)
    assert extract_joint_rgb_lbp(rgb).shape == (64,)


def test_lbp_features_are_finite() -> None:
    rgb = np.full((24, 24, 3), 255, dtype=np.uint8)
    rgb[4:20, 4:20, :] = [80, 130, 180]

    features = extract_rgb_channel_lbp(rgb, use_content_mask=True)

    assert np.all(np.isfinite(features))
    assert features.sum() > 0
