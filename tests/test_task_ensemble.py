from pdhms.ml.task_ensemble import fuse_subject_predictions, reliability_weights


def test_reliability_weights_are_smoothed() -> None:
    weights = reliability_weights({1: 0.40, 2: 0.80}, epsilon=0.05)

    assert weights[1] > 0
    assert weights[2] > weights[1]


def test_top_k_ensemble_handles_missing_tasks() -> None:
    rows = [
        {
            "repeat": 1,
            "outer_fold": 1,
            "subject_id": "00001",
            "task_id": 2,
            "descriptor": "rgb_multiscale",
            "classifier": "linear_svm",
            "y_true": "PD",
            "y_pred": "PD",
            "probability_pd": 0.7,
        }
    ]

    fused = fuse_subject_predictions(
        rows,
        strategy="top_k_probability",
        task_scores={3: 0.9},
        top_k=1,
        threshold=0.5,
    )

    assert fused[0].subject_id == "00001"
    assert fused[0].y_pred == "PD"
