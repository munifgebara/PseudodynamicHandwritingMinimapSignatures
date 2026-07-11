"""Subject-level ensemble strategies over task-level predictions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ImagePrediction:
    """Prediction for one minimap image in an outer validation fold."""

    fold_index: int
    subject_id: str
    task_id: int
    y_true: str
    y_pred: str
    probabilities: dict[str, float] | None = None


@dataclass(frozen=True)
class SubjectPrediction:
    """Aggregated prediction for one subject in an outer validation fold."""

    fold_index: int
    subject_id: str
    y_true: str
    y_pred: str
    strategy: str
    tasks: tuple[int, ...]
    probabilities: dict[str, float] | None = None


def majority_vote(
    predictions: Sequence[ImagePrediction],
    *,
    labels: Sequence[str],
) -> list[SubjectPrediction]:
    """Aggregate task predictions with simple majority voting."""

    return _ensemble_by_subject(predictions, labels=labels, strategy="majority")


def weighted_vote(
    predictions: Sequence[ImagePrediction],
    *,
    labels: Sequence[str],
    task_weights: dict[int, float] | None,
) -> list[SubjectPrediction]:
    """Aggregate task predictions using task-level validation weights."""

    return _ensemble_by_subject(
        predictions,
        labels=labels,
        strategy="weighted",
        task_weights=task_weights,
    )


def probability_average(
    predictions: Sequence[ImagePrediction],
    *,
    labels: Sequence[str],
    task_weights: dict[int, float] | None = None,
    strategy_name: str = "probability_average",
) -> list[SubjectPrediction]:
    """Aggregate task predictions with simple or weighted probability averaging."""

    if any(prediction.probabilities is None for prediction in predictions):
        return []
    return _ensemble_by_subject(
        predictions,
        labels=labels,
        strategy=strategy_name,
        task_weights=task_weights,
        use_probabilities=True,
    )


def average_tasks_per_subject(predictions: Sequence[ImagePrediction]) -> float:
    """Return the average number of available task predictions per subject."""

    grouped = _group_by_subject(predictions)
    if not grouped:
        return 0.0
    return float(np.mean([len(items) for items in grouped.values()]))


def _ensemble_by_subject(
    predictions: Sequence[ImagePrediction],
    *,
    labels: Sequence[str],
    strategy: str,
    task_weights: dict[int, float] | None = None,
    use_probabilities: bool = False,
) -> list[SubjectPrediction]:
    labels = tuple(labels)
    subject_predictions: list[SubjectPrediction] = []

    for subject_id, items in sorted(_group_by_subject(predictions).items()):
        y_true_values = {item.y_true for item in items}
        if len(y_true_values) != 1:
            raise ValueError(f"Subject {subject_id} has inconsistent labels: {y_true_values}")

        if use_probabilities:
            probabilities = _average_probabilities(
                items,
                labels=labels,
                task_weights=task_weights,
            )
            y_pred = _best_label(probabilities, labels)
        else:
            vote_scores = _vote_scores(items, labels=labels, task_weights=task_weights)
            tied_labels = _tied_labels(vote_scores)
            if len(tied_labels) == 1:
                y_pred = tied_labels[0]
                probabilities = _average_probabilities(items, labels=labels)
            else:
                probabilities = _average_probabilities(items, labels=labels)
                if probabilities:
                    y_pred = _best_label(probabilities, tied_labels)
                else:
                    y_pred = sorted(tied_labels)[0]

        subject_predictions.append(
            SubjectPrediction(
                fold_index=items[0].fold_index,
                subject_id=subject_id,
                y_true=items[0].y_true,
                y_pred=y_pred,
                strategy=strategy,
                tasks=tuple(sorted({item.task_id for item in items})),
                probabilities=probabilities or None,
            )
        )

    return subject_predictions


def _group_by_subject(
    predictions: Sequence[ImagePrediction],
) -> dict[str, list[ImagePrediction]]:
    grouped: dict[str, list[ImagePrediction]] = defaultdict(list)
    for prediction in predictions:
        grouped[prediction.subject_id].append(prediction)
    return dict(grouped)


def _vote_scores(
    predictions: Sequence[ImagePrediction],
    *,
    labels: Sequence[str],
    task_weights: dict[int, float] | None,
) -> dict[str, float]:
    scores = {label: 0.0 for label in labels}
    for prediction in predictions:
        weight = float((task_weights or {}).get(prediction.task_id, 1.0))
        scores[prediction.y_pred] = scores.get(prediction.y_pred, 0.0) + weight
    return scores


def _tied_labels(scores: dict[str, float]) -> list[str]:
    if not scores:
        return []
    best_score = max(scores.values())
    return [label for label, score in scores.items() if score == best_score]


def _average_probabilities(
    predictions: Sequence[ImagePrediction],
    *,
    labels: Sequence[str],
    task_weights: dict[int, float] | None = None,
) -> dict[str, float]:
    probability_rows = [
        prediction for prediction in predictions if prediction.probabilities is not None
    ]
    if not probability_rows:
        return {}

    totals = {label: 0.0 for label in labels}
    total_weight = 0.0
    for prediction in probability_rows:
        weight = float((task_weights or {}).get(prediction.task_id, 1.0))
        total_weight += weight
        for label in labels:
            totals[label] += weight * float(prediction.probabilities.get(label, 0.0))

    if total_weight <= 0:
        return {label: 0.0 for label in labels}
    return {label: totals[label] / total_weight for label in labels}


def _best_label(scores: dict[str, float], labels: Sequence[str]) -> str:
    if not scores:
        return sorted(labels)[0]
    max_score = max(scores.get(label, 0.0) for label in labels)
    tied = [label for label in labels if scores.get(label, 0.0) == max_score]
    return sorted(tied)[0]
