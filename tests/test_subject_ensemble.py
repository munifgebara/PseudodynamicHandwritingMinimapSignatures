from pdhms.ml.subject_ensemble import ImagePrediction, majority_vote, weighted_vote


def test_majority_vote_uses_probabilities_to_break_ties() -> None:
    predictions = [
        ImagePrediction(1, "00001", 1, "PD", "PD", {"H": 0.40, "PD": 0.60}),
        ImagePrediction(1, "00001", 2, "PD", "H", {"H": 0.45, "PD": 0.55}),
    ]

    subject_predictions = majority_vote(predictions, labels=("H", "PD"))

    assert subject_predictions[0].y_pred == "PD"


def test_weighted_vote_respects_task_weights() -> None:
    predictions = [
        ImagePrediction(1, "00001", 1, "PD", "H", None),
        ImagePrediction(1, "00001", 2, "PD", "PD", None),
    ]

    subject_predictions = weighted_vote(
        predictions,
        labels=("H", "PD"),
        task_weights={1: 0.1, 2: 0.9},
    )

    assert subject_predictions[0].y_pred == "PD"
