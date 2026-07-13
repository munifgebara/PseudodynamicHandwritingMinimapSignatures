"""Task fusion helpers for the Minimap V2 scientific baseline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class FusionStrategy:
    """One subject-level task-fusion strategy."""

    name: str
    top_k: int | None
    weighted: bool
    majority: bool = False


FUSION_STRATEGIES: tuple[FusionStrategy, ...] = (
    FusionStrategy("E0_majority_all_tasks", None, False, True),
    FusionStrategy("E1_probability_average_all_tasks", None, False),
    FusionStrategy("E2_top2_probability_average", 2, False),
    FusionStrategy("E3_top3_probability_average", 3, False),
    FusionStrategy("E4_top4_probability_average", 4, False),
    FusionStrategy("E5_top2_reliability_weighted", 2, True),
    FusionStrategy("E6_top3_reliability_weighted", 3, True),
    FusionStrategy("E7_top4_reliability_weighted", 4, True),
    FusionStrategy("E8_reliability_weighted_all_tasks", None, True),
)


def select_tasks_by_inner_score(task_scores: dict[int, float], top_k: int | None) -> tuple[int, ...]:
    """Select task IDs using only inner-training reliability scores."""

    if top_k is None or top_k <= 0:
        return tuple(sorted(task_scores))
    ordered = sorted(task_scores.items(), key=lambda item: (-item[1], item[0]))
    return tuple(sorted(int(task_id) for task_id, _ in ordered[:top_k]))


def reliability_weights(
    task_scores: dict[int, float],
    *,
    selected_tasks: Sequence[int] | None = None,
    epsilon: float = 0.05,
    formula: str = "max(inner_macro_f1_minus_0.5,0)+epsilon",
) -> dict[int, float]:
    """Convert inner Macro F1 scores into normalized task weights."""

    selected = set(int(task_id) for task_id in selected_tasks) if selected_tasks else set(task_scores)
    raw: dict[int, float] = {}
    for task_id, score in task_scores.items():
        if int(task_id) not in selected:
            continue
        if formula == "inner_macro_f1":
            raw[int(task_id)] = max(float(score), epsilon)
        else:
            raw[int(task_id)] = max(float(score) - 0.5, 0.0) + epsilon
    total = sum(raw.values())
    if total <= 0:
        return {task_id: 1.0 / max(len(raw), 1) for task_id in raw}
    return {task_id: weight / total for task_id, weight in raw.items()}


def threshold_from_inner_predictions(
    rows: Sequence[dict[str, object]],
    *,
    thresholds: Sequence[float] = (0.40, 0.45, 0.50, 0.55, 0.60),
) -> float:
    """Choose a threshold using training/inner prediction rows."""

    if not rows:
        return 0.5
    y_true = np.asarray([str(row["y_true"]) for row in rows])
    probabilities = np.asarray([float(row["probability_pd"]) for row in rows])
    best_threshold = 0.5
    best_score = -1.0
    for threshold in thresholds:
        y_pred = np.where(probabilities >= threshold, "PD", "H")
        score = f1_score(y_true, y_pred, labels=["H", "PD"], average="macro", zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold


def fuse_oof_rows(
    rows: Sequence[dict[str, object]],
    *,
    strategy: FusionStrategy,
    task_scores_by_split: dict[tuple[int, int], dict[int, float]],
    threshold_by_split: dict[tuple[int, int], float],
    weight_formula: str = "max(inner_macro_f1_minus_0.5,0)+epsilon",
) -> list[dict[str, object]]:
    """Fuse task-level OOF rows into subject-level rows."""

    grouped: dict[tuple[int, int, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (int(row["repeat"]), int(row["outer_fold"]), str(row["subject_id"]))
        grouped[key].append(row)

    fused_rows: list[dict[str, object]] = []
    for (repeat, outer_fold, subject_id), subject_rows in sorted(grouped.items()):
        split_key = (repeat, outer_fold)
        task_scores = task_scores_by_split.get(split_key, {})
        selected_tasks = select_tasks_by_inner_score(task_scores, strategy.top_k)
        usable = [
            row for row in subject_rows if not selected_tasks or int(row["task_id"]) in selected_tasks
        ]
        if not usable:
            usable = subject_rows
        present_tasks = tuple(sorted(int(row["task_id"]) for row in usable))
        y_true_values = {str(row["y_true"]) for row in usable}
        if len(y_true_values) != 1:
            raise ValueError(f"Inconsistent labels for subject {subject_id}: {y_true_values}")

        if strategy.majority:
            votes = Counter(str(row["y_pred"]) for row in usable)
            probability_pd = float(np.mean([float(row["probability_pd"]) for row in usable]))
            max_votes = max(votes.values())
            tied = sorted(label for label, count in votes.items() if count == max_votes)
            y_pred = tied[0] if len(tied) == 1 else ("PD" if probability_pd >= 0.5 else "H")
        else:
            weights = (
                reliability_weights(
                    task_scores,
                    selected_tasks=present_tasks,
                    formula=weight_formula,
                )
                if strategy.weighted
                else {}
            )
            probability_pd = _weighted_probability(usable, weights)
            threshold = threshold_by_split.get(split_key, 0.5)
            y_pred = "PD" if probability_pd >= threshold else "H"

        threshold = threshold_by_split.get(split_key, 0.5)
        fused_rows.append(
            {
                "repeat": repeat,
                "outer_fold": outer_fold,
                "subject_id": subject_id,
                "y_true": next(iter(y_true_values)),
                "y_pred": y_pred,
                "probability_pd": float(np.clip(probability_pd, 0.0, 1.0)),
                "fusion": strategy.name,
                "selected_tasks": " ".join(str(task_id) for task_id in present_tasks),
                "selected_threshold": float(threshold),
                "weight_formula": weight_formula if strategy.weighted else "",
                "task_weights": _weights_text(task_scores, present_tasks, strategy.weighted, weight_formula),
                "missing_tasks": " ".join(
                    str(task_id) for task_id in sorted(set(task_scores) - set(present_tasks))
                ),
            }
        )
    return fused_rows


def aggregate_subject_repetitions(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate repeated subject predictions into one row per subject and method."""

    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["fusion"]), str(row["subject_id"]))].append(row)

    aggregated: list[dict[str, object]] = []
    for (fusion, subject_id), subject_rows in sorted(grouped.items()):
        probabilities = [float(row["probability_pd"]) for row in subject_rows]
        thresholds = [float(row["selected_threshold"]) for row in subject_rows]
        threshold = float(np.mean(thresholds)) if thresholds else 0.5
        probability = float(np.mean(probabilities)) if probabilities else 0.5
        labels = {str(row["y_true"]) for row in subject_rows}
        selected_tasks = sorted({task for row in subject_rows for task in str(row["selected_tasks"]).split()})
        aggregated.append(
            {
                "fusion": fusion,
                "subject_id": subject_id,
                "y_true": next(iter(labels)) if labels else "",
                "probability_mean": probability,
                "y_pred": "PD" if probability >= threshold else "H",
                "threshold_mean": threshold,
                "repeat_probabilities": " ".join(f"{value:.6f}" for value in probabilities),
                "tasks_used": " ".join(selected_tasks),
                "n_repeats": len(subject_rows),
            }
        )
    return aggregated


def _weighted_probability(rows: Sequence[dict[str, object]], weights: dict[int, float]) -> float:
    total = 0.0
    numerator = 0.0
    for row in rows:
        task_id = int(row["task_id"])
        weight = float(weights.get(task_id, 1.0))
        total += weight
        numerator += weight * float(row["probability_pd"])
    if total <= 0:
        return 0.5
    return float(numerator / total)


def _weights_text(
    task_scores: dict[int, float],
    selected_tasks: Sequence[int],
    weighted: bool,
    formula: str,
) -> str:
    if not weighted:
        return ""
    weights = reliability_weights(task_scores, selected_tasks=selected_tasks, formula=formula)
    return " ".join(f"{task_id}:{weights[task_id]:.6f}" for task_id in sorted(weights))
