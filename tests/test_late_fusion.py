from pdhms.ml.dynamic_minimap_fusion_runner import _late_fusion_rows


def test_late_fusion_uses_aligned_probabilities() -> None:
    base = {
        "repeat": 1,
        "outer_fold": 1,
        "subject_id": "00001",
        "task_id": 2,
        "classifier": "logistic_regression",
        "level": "task",
        "y_true": "PD",
        "task_fusion": "none",
        "status": "completed",
    }
    rows = [
        {**base, "representation": "dynamic_only", "probability_pd": 0.8, "y_pred": "PD", "inner_macro_f1": 0.7},
        {**base, "representation": "minimap_only", "probability_pd": 0.2, "y_pred": "H", "inner_macro_f1": 0.7},
    ]

    fused = _late_fusion_rows(rows)

    assert len(fused) == 1
    assert fused[0]["representation"] == "late_probability_fusion"
    assert fused[0]["probability_pd"] == 0.5
