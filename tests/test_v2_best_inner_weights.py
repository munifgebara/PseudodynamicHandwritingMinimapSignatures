from __future__ import annotations

import numpy as np

from pdhms.ml.minimap_v2_best_ensemble import (
    effective_stratified_group_folds,
    reliability_weights_from_scores,
)


def test_reliability_weights_follow_fixed_formula() -> None:
    weights = reliability_weights_from_scores({1: 0.60, 3: 0.80, 7: 0.40})
    raw = {1: 0.10, 3: 0.30, 7: 0.01}
    total = sum(raw.values())

    assert np.isclose(weights[1], raw[1] / total)
    assert np.isclose(weights[3], raw[3] / total)
    assert np.isclose(weights[7], raw[7] / total)
    assert np.isclose(sum(weights.values()), 1.0)


def test_effective_folds_are_group_limited() -> None:
    folds = effective_stratified_group_folds(
        ["H", "H", "PD", "PD"],
        ["00001", "00002", "00003", "00004"],
        5,
    )

    assert folds == 2
