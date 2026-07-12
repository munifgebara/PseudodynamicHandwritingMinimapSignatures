from pdhms.ml.dynamic_minimap_fusion_runner import _complementarity


def test_complementarity_analysis_records_error_overlap() -> None:
    base = {
        "repeat": 1,
        "outer_fold": 1,
        "subject_id": "00001",
        "task_id": 2,
        "classifier": "logistic_regression",
        "level": "task",
        "y_true": "PD",
        "status": "completed",
    }
    rows = [
        {**base, "representation": "dynamic_only", "y_pred": "H", "probability_pd": 0.4},
        {**base, "representation": "minimap_only", "y_pred": "PD", "probability_pd": 0.7},
        {**base, "representation": "early_fusion", "y_pred": "PD", "probability_pd": 0.8},
    ]

    detail, summary = _complementarity(rows)

    assert len(detail) == 1
    assert summary["status"] == "completed"
    assert summary["dynamic_only_error_rate"] == 1.0
    assert summary["fusion_correction_rate"] == 1.0
