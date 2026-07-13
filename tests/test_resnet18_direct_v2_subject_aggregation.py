from __future__ import annotations

from pdhms.ml.minimap_v2_resnet18 import aggregate_ensemble_predictions


def test_subject_aggregation_produces_one_row_per_subject() -> None:
    rows = []
    for subject in range(1, 76):
        label = "PD" if subject % 2 else "H"
        for repeat in range(1, 6):
            rows.append(
                {
                    "repeat": repeat,
                    "subject_id": f"{subject:05d}",
                    "probability_pd": 0.7 if label == "PD" else 0.3,
                    "y_true": label,
                    "tasks_used": "1 3 7",
                    "task_weights": "1:0.333333 3:0.333333 7:0.333334",
                }
            )
    aggregated = aggregate_ensemble_predictions(rows, total_repeats=5)
    assert len(aggregated) == 75
    assert len({row["subject_id"] for row in aggregated}) == 75
    assert all(row["probability_repeat_5"] != "" for row in aggregated)
