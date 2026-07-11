"""Subject-level fusion for task-specific model predictions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EnsembleConfig:
    """Configuration for subject-level task fusion."""

    strategy: str
    top_k: int | None = None
    threshold: float = 0.5


@dataclass(frozen=True)
class SubjectFusionPrediction:
    """One subject-level fused prediction."""

    repeat: int
    outer_fold: int
    subject_id: str
    descriptor: str
    classifier: str
    ensemble_strategy: str
    y_true: str
    y_pred: str
    probability_pd: float
    selected_tasks: tuple[int, ...]
    selected_threshold: float


def reliability_weights(
    task_scores: dict[int, float],
    *,
    epsilon: float = 0.05,
) -> dict[int, float]:
    """Convert inner Macro F1 task scores into smoothed reliability weights."""

    if not task_scores:
        return {}
    weights = {
        int(task_id): max(float(score) - 0.5, 0.0) + epsilon
        for task_id, score in task_scores.items()
    }
    total = sum(weights.values())
    if total <= 0:
        return {task_id: 1.0 for task_id in weights}
    return {task_id: weight / total for task_id, weight in weights.items()}


def fuse_subject_predictions(
    task_rows: Sequence[dict[str, object]],
    *,
    strategy: str,
    task_scores: dict[int, float],
    top_k: int | None = None,
    threshold: float = 0.5,
) -> list[SubjectFusionPrediction]:
    """Fuse task-level predictions into one prediction per subject."""

    grouped: dict[tuple[int, int, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in task_rows:
        key = (
            int(row["repeat"]),
            int(row["outer_fold"]),
            str(row["subject_id"]),
            str(row["descriptor"]),
            str(row["classifier"]),
        )
        grouped[key].append(row)

    selected_task_ids = _selected_tasks(task_scores, top_k)
    weights = reliability_weights(task_scores)
    predictions: list[SubjectFusionPrediction] = []

    for key, rows in grouped.items():
        repeat, outer_fold, subject_id, descriptor, classifier = key
        usable_rows = [
            row
            for row in rows
            if not selected_task_ids or int(row["task_id"]) in selected_task_ids
        ]
        if not usable_rows:
            usable_rows = rows

        y_true_values = {str(row["y_true"]) for row in usable_rows}
        if len(y_true_values) != 1:
            raise ValueError(f"Inconsistent subject labels for {subject_id}: {y_true_values}")

        if strategy == "majority":
            y_pred, probability_pd = _majority_vote(usable_rows)
        elif strategy == "probability_average":
            probability_pd = _weighted_probability(usable_rows, {})
            y_pred = "PD" if probability_pd >= threshold else "H"
        elif strategy == "reliability_weighted_probability":
            probability_pd = _weighted_probability(usable_rows, weights)
            y_pred = "PD" if probability_pd >= threshold else "H"
        elif strategy == "top_k_probability":
            probability_pd = _weighted_probability(usable_rows, {})
            y_pred = "PD" if probability_pd >= threshold else "H"
        else:
            raise ValueError(f"Unsupported ensemble strategy: {strategy}")

        predictions.append(
            SubjectFusionPrediction(
                repeat=repeat,
                outer_fold=outer_fold,
                subject_id=subject_id,
                descriptor=descriptor,
                classifier=classifier,
                ensemble_strategy=strategy,
                y_true=next(iter(y_true_values)),
                y_pred=y_pred,
                probability_pd=float(np.clip(probability_pd, 0.0, 1.0)),
                selected_tasks=tuple(sorted(int(row["task_id"]) for row in usable_rows)),
                selected_threshold=float(threshold),
            )
        )

    return sorted(
        predictions,
        key=lambda item: (
            item.repeat,
            item.outer_fold,
            item.subject_id,
            item.descriptor,
            item.classifier,
            item.ensemble_strategy,
        ),
    )


def threshold_from_task_thresholds(
    task_thresholds: dict[int, float],
    *,
    selected_tasks: Sequence[int] | None = None,
) -> float:
    """Combine inner-CV task thresholds without using outer-test data."""

    if selected_tasks:
        values = [
            float(task_thresholds[task_id])
            for task_id in selected_tasks
            if task_id in task_thresholds
        ]
    else:
        values = [float(value) for value in task_thresholds.values()]
    if not values:
        return 0.5
    return float(np.clip(np.mean(values), 0.05, 0.95))


def _selected_tasks(task_scores: dict[int, float], top_k: int | None) -> set[int]:
    if top_k is None or top_k <= 0 or not task_scores:
        return set()
    ordered = sorted(task_scores.items(), key=lambda item: item[1], reverse=True)
    return {int(task_id) for task_id, _ in ordered[:top_k]}


def _majority_vote(rows: Sequence[dict[str, object]]) -> tuple[str, float]:
    votes = Counter(str(row["y_pred"]) for row in rows)
    max_votes = max(votes.values())
    tied = sorted(label for label, count in votes.items() if count == max_votes)
    probability_pd = _weighted_probability(rows, {})
    if len(tied) == 1:
        return tied[0], probability_pd
    return ("PD" if probability_pd >= 0.5 else "H"), probability_pd


def _weighted_probability(
    rows: Sequence[dict[str, object]],
    weights: dict[int, float],
) -> float:
    total = 0.0
    weighted_sum = 0.0
    for row in rows:
        task_id = int(row["task_id"])
        weight = float(weights.get(task_id, 1.0))
        total += weight
        weighted_sum += weight * float(row["probability_pd"])
    if total <= 0:
        return 0.5
    return float(weighted_sum / total)
