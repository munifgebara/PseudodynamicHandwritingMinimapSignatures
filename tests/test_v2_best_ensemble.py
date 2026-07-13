from __future__ import annotations

import numpy as np

from pdhms.ml.minimap_v2_best_ensemble import fuse_split_predictions


def test_missing_tasks_renormalize_available_weights() -> None:
    rows = [
        {"task_id": 3, "subject_id": "00001", "y_true": "PD", "probability_pd": 0.8},
        {"task_id": 7, "subject_id": "00001", "y_true": "PD", "probability_pd": 0.2},
    ]
    split = {"repeat": 1, "outer_fold": 1}
    fused = fuse_split_predictions(rows, {1: 0.8, 3: 0.1, 7: 0.1}, split, (1, 3, 7))

    assert len(fused) == 1
    assert fused[0]["missing_tasks"] == "1"
    assert np.isclose(float(fused[0]["probability_pd"]), 0.5)
    assert fused[0]["task_weights"] == "3:0.500000 7:0.500000"
