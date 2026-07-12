from pdhms.ml.sensitivity_analysis import filter_invalid_subject_tasks, sensitivity_metrics


def test_sensitivity_filter_removes_only_invalid_subject_task() -> None:
    rows = [
        {"subject_id": "00001", "task_id": 2, "y_true": "H", "y_pred": "H", "probability_pd": 0.2},
        {"subject_id": "00001", "task_id": 3, "y_true": "H", "y_pred": "H", "probability_pd": 0.3},
        {"subject_id": "00002", "task_id": 2, "y_true": "PD", "y_pred": "PD", "probability_pd": 0.8},
    ]

    filtered = filter_invalid_subject_tasks(rows, {("00001", 2)})

    assert len(filtered) == 2
    assert {int(row["task_id"]) for row in filtered if row["subject_id"] == "00001"} == {3}


def test_sensitivity_metrics_use_null_for_insufficient_data() -> None:
    rows = sensitivity_metrics([], [])

    assert rows[0]["status"] == "insufficient_data"
    assert rows[0]["macro_f1"] is None
