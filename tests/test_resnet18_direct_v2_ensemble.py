from __future__ import annotations

from pdhms.ml.minimap_v2_resnet18 import THRESHOLD, fuse_split_predictions


def test_missing_task_renormalizes_available_weights_and_fixed_threshold() -> None:
    rows = [
        {"subject_id": "00001", "task_id": 3, "probability_pd": 0.4, "y_true": "PD"},
        {"subject_id": "00001", "task_id": 7, "probability_pd": 0.8, "y_true": "PD"},
    ]
    fused = fuse_split_predictions(rows, {1: 0.8, 3: 0.1, 7: 0.1}, {"repeat": 1, "outer_fold": 1})
    assert len(fused) == 1
    assert fused[0]["probability_pd"] == 0.6000000000000001
    assert fused[0]["y_pred"] == "PD"
    assert fused[0]["threshold"] == THRESHOLD == 0.50
    assert fused[0]["missing_tasks"] == "1"
    assert fused[0]["task_weights"] == "3:0.500000 7:0.500000"
