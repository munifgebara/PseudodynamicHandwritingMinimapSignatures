from __future__ import annotations

import math

from pdhms.ml.minimap_v2_resnet18 import reliability_weights


def test_task_weights_use_inner_macro_f1_formula_and_normalize() -> None:
    weights = reliability_weights({1: 0.70, 3: 0.50, 7: 0.40})
    assert math.isclose(sum(weights.values()), 1.0)
    assert weights[1] > weights[3]
    assert weights[3] == weights[7]
