"""Stacked probability fusion for task-specific predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class StackingDataset:
    """Subject-level task-probability matrix for stacking."""

    subject_ids: tuple[str, ...]
    y: np.ndarray
    x: np.ndarray
    task_means: dict[int, float]
    tasks: tuple[int, ...]


def build_stacking_dataset(
    task_rows: Sequence[dict[str, object]],
    *,
    tasks: Sequence[int],
) -> StackingDataset:
    """Build task probability and missing-indicator features by subject."""

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in task_rows:
        grouped.setdefault(str(row["subject_id"]), []).append(row)

    task_list = tuple(int(task) for task in tasks)
    task_means = _task_probability_means(task_rows, task_list)
    subject_ids = tuple(sorted(grouped))
    x_rows: list[list[float]] = []
    y_rows: list[str] = []

    for subject_id in subject_ids:
        rows = grouped[subject_id]
        y_values = {str(row["y_true"]) for row in rows}
        if len(y_values) != 1:
            raise ValueError(f"Inconsistent labels for stacking subject {subject_id}.")
        task_probability = {int(row["task_id"]): float(row["probability_pd"]) for row in rows}
        probabilities = [
            task_probability.get(task_id, task_means.get(task_id, 0.5))
            for task_id in task_list
        ]
        missing = [0.0 if task_id in task_probability else 1.0 for task_id in task_list]
        x_rows.append([*probabilities, *missing])
        y_rows.append(next(iter(y_values)))

    return StackingDataset(
        subject_ids=subject_ids,
        y=np.asarray(y_rows),
        x=np.asarray(x_rows, dtype=float),
        task_means=task_means,
        tasks=task_list,
    )


def fit_stacking_meta_classifier(dataset: StackingDataset, *, random_seed: int = 42) -> Pipeline:
    """Fit a logistic-regression meta-classifier on OOF task probabilities."""

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "meta_classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=random_seed,
                ),
            ),
        ]
    )
    model.fit(dataset.x, dataset.y)
    return model


def predict_stacking_subjects(
    model: Pipeline,
    dataset: StackingDataset,
    *,
    threshold: float = 0.5,
) -> list[dict[str, object]]:
    """Predict subject labels from a fitted stacking meta-classifier."""

    probabilities = model.predict_proba(dataset.x)
    classes = list(model.named_steps["meta_classifier"].classes_)
    pd_index = classes.index("PD") if "PD" in classes else -1
    probability_pd = np.clip(probabilities[:, pd_index], 0.0, 1.0)
    y_pred = np.where(probability_pd >= threshold, "PD", "H")
    return [
        {
            "subject_id": subject_id,
            "y_true": str(y_true),
            "y_pred": str(prediction),
            "probability_pd": float(probability),
        }
        for subject_id, y_true, prediction, probability in zip(
            dataset.subject_ids,
            dataset.y,
            y_pred,
            probability_pd,
        )
    ]


def _task_probability_means(
    task_rows: Sequence[dict[str, object]],
    tasks: Sequence[int],
) -> dict[int, float]:
    means: dict[int, float] = {}
    for task_id in tasks:
        values = [
            float(row["probability_pd"])
            for row in task_rows
            if int(row["task_id"]) == int(task_id)
        ]
        means[int(task_id)] = float(np.mean(values)) if values else 0.5
    return means
