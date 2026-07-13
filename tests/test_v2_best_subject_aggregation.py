from __future__ import annotations

from pdhms.ml.minimap_v2_best_ensemble import aggregate_ensemble_predictions


def test_subject_aggregation_produces_one_line_per_subject() -> None:
    rows = [
        {
            "repeat": 1,
            "subject_id": "00001",
            "y_true": "PD",
            "probability_pd": 0.8,
            "tasks_used": "1 3",
            "task_weights": "1:0.250000 3:0.750000",
        },
        {
            "repeat": 2,
            "subject_id": "00001",
            "y_true": "PD",
            "probability_pd": 0.6,
            "tasks_used": "3 7",
            "task_weights": "3:0.500000 7:0.500000",
        },
    ]

    aggregated = aggregate_ensemble_predictions(rows, total_repeats=2)

    assert len(aggregated) == 1
    assert aggregated[0]["subject_id"] == "00001"
    assert aggregated[0]["available_tasks"] == "1 3 7"
    assert aggregated[0]["final_prediction"] == "PD"
