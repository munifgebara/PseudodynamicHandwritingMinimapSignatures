from pdhms.ml.probability_stacking import (
    build_stacking_dataset,
    fit_stacking_meta_classifier,
    predict_stacking_subjects,
)


def test_stacking_uses_subject_task_matrix_with_missing_indicators() -> None:
    rows = [
        {"subject_id": "00001", "task_id": 1, "y_true": "H", "probability_pd": 0.2},
        {"subject_id": "00002", "task_id": 1, "y_true": "PD", "probability_pd": 0.8},
        {"subject_id": "00002", "task_id": 2, "y_true": "PD", "probability_pd": 0.7},
    ]

    dataset = build_stacking_dataset(rows, tasks=(1, 2))

    assert dataset.x.shape == (2, 4)
    assert dataset.x[0, 3] == 1.0


def test_stacking_probabilities_are_between_zero_and_one() -> None:
    rows = [
        {"subject_id": "00001", "task_id": 1, "y_true": "H", "probability_pd": 0.1},
        {"subject_id": "00001", "task_id": 2, "y_true": "H", "probability_pd": 0.2},
        {"subject_id": "00002", "task_id": 1, "y_true": "PD", "probability_pd": 0.8},
        {"subject_id": "00002", "task_id": 2, "y_true": "PD", "probability_pd": 0.9},
    ]
    dataset = build_stacking_dataset(rows, tasks=(1, 2))
    model = fit_stacking_meta_classifier(dataset)

    predictions = predict_stacking_subjects(model, dataset)

    assert all(0.0 <= item["probability_pd"] <= 1.0 for item in predictions)
