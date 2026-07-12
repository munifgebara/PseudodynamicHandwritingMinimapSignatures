"""Subject-level task fusion for minimap texture predictions."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

LABELS = ("H", "PD")


def fuse_task_predictions(
    rows: Sequence[dict[str, Any]],
    *,
    task_weights: dict[int, float] | None = None,
    thresholds: Sequence[float] = (0.4, 0.45, 0.5, 0.55, 0.6),
    strategies: Sequence[str] = (
        "majority",
        "probability_average",
        "top2_probability_average",
        "top3_probability_average",
        "top4_probability_average",
        "top3_reliability_weighted_probability_average",
        "top4_reliability_weighted_probability_average",
    ),
) -> list[dict[str, Any]]:
    """Fuse task-level predictions into subject-level predictions."""

    task_weights = task_weights or {}
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("repeat"),
            row.get("outer_fold"),
            row.get("scenario"),
            row.get("descriptor_set"),
            row.get("classifier"),
            row.get("modeling"),
        )
        grouped[key].append(row)

    fused_rows: list[dict[str, Any]] = []
    for key, key_rows in grouped.items():
        subject_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in key_rows:
            subject_groups[str(row["subject_id"])].append(row)
        for strategy in strategies:
            for threshold in _thresholds_for_strategy(strategy, thresholds):
                for subject_id, subject_rows in subject_groups.items():
                    selected = _select_rows_for_strategy(subject_rows, strategy, task_weights)
                    if not selected:
                        continue
                    probability_pd = _fused_probability(selected, strategy, task_weights)
                    if strategy == "majority":
                        y_pred = _majority_vote(selected, probability_pd, threshold)
                    else:
                        y_pred = "PD" if probability_pd >= threshold else "H"
                    selected_classifiers = Counter(
                        str(row.get("selected_classifier", row.get("classifier", "")))
                        for row in selected
                    )
                    fused_rows.append(
                        {
                            "repeat": key[0],
                            "outer_fold": key[1],
                            "subject_id": subject_id,
                            "task_id": "",
                            "scenario": key[2],
                            "descriptor_set": key[3],
                            "classifier": key[4],
                            "selected_classifier": selected_classifiers.most_common(1)[0][0]
                            if selected_classifiers
                            else "",
                            "modeling": key[5],
                            "level": "subject",
                            "fusion": strategy,
                            "selected_tasks": " ".join(str(row["task_id"]) for row in selected),
                            "selected_threshold": threshold,
                            "y_true": selected[0]["y_true"],
                            "y_pred": y_pred,
                            "probability_pd": probability_pd,
                            "n_tasks": len(selected),
                        }
                    )
    return fused_rows


def reliability_weights(inner_scores_by_task: dict[int, float], *, epsilon: float = 0.05) -> dict[int, float]:
    """Smooth inner-CV task scores into non-negative reliability weights."""

    weights = {}
    for task_id, score in inner_scores_by_task.items():
        if score is None or not np.isfinite(float(score)):
            weights[int(task_id)] = 1.0
        else:
            weights[int(task_id)] = max(float(score) - 0.5, 0.0) + epsilon
    return weights


def _thresholds_for_strategy(strategy: str, thresholds: Sequence[float]) -> tuple[float, ...]:
    if strategy == "majority":
        return (0.5,)
    return tuple(float(threshold) for threshold in thresholds)


def _select_rows_for_strategy(
    rows: Sequence[dict[str, Any]],
    strategy: str,
    task_weights: dict[int, float],
) -> list[dict[str, Any]]:
    sorted_rows = sorted(rows, key=lambda row: (int(row["task_id"]), str(row.get("subject_id"))))
    if not strategy.startswith("top"):
        return sorted_rows
    top_k = int(strategy[3])
    ranked_tasks = sorted(
        {int(row["task_id"]) for row in sorted_rows},
        key=lambda task_id: task_weights.get(task_id, 1.0),
        reverse=True,
    )
    selected_tasks = set(ranked_tasks[:top_k])
    return [row for row in sorted_rows if int(row["task_id"]) in selected_tasks]


def _fused_probability(
    rows: Sequence[dict[str, Any]],
    strategy: str,
    task_weights: dict[int, float],
) -> float:
    probabilities = np.asarray([float(row["probability_pd"]) for row in rows], dtype=float)
    if "reliability_weighted" not in strategy:
        return float(np.mean(probabilities))
    weights = np.asarray([task_weights.get(int(row["task_id"]), 1.0) for row in rows], dtype=float)
    if not np.any(weights > 0):
        weights = np.ones_like(weights)
    return float(np.average(probabilities, weights=weights))


def _majority_vote(rows: Sequence[dict[str, Any]], probability_pd: float, threshold: float) -> str:
    votes = Counter(str(row["y_pred"]) for row in rows)
    if votes["PD"] > votes["H"]:
        return "PD"
    if votes["H"] > votes["PD"]:
        return "H"
    return "PD" if probability_pd >= threshold else "H"
