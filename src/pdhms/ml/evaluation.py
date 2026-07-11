"""Evaluation helpers for classification experiments."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SCALAR_METRIC_KEYS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
)


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str],
    y_probability: np.ndarray | None = None,
    probability_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute standard classification metrics for one prediction set."""

    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    label_list = list(labels)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "macro_precision": float(
            precision_score(
                y_true_array,
                y_pred_array,
                labels=label_list,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true_array,
                y_pred_array,
                labels=label_list,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true_array,
                y_pred_array,
                labels=label_list,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true_array,
                y_pred_array,
                labels=label_list,
                average="weighted",
                zero_division=0,
            )
        ),
    }
    metrics["confusion_matrix"] = confusion_matrix(
        y_true_array,
        y_pred_array,
        labels=label_list,
    ).tolist()
    metrics["classification_report"] = classification_report(
        y_true_array,
        y_pred_array,
        labels=label_list,
        output_dict=True,
        zero_division=0,
    )
    metrics["roc_auc"] = _roc_auc_or_none(
        y_true_array,
        y_probability,
        labels=label_list,
        probability_labels=probability_labels,
    )
    return metrics


def summarize_fold_metrics(
    fold_metrics: Sequence[dict[str, Any]],
    *,
    metric_keys: Iterable[str] = SCALAR_METRIC_KEYS,
) -> dict[str, float | None]:
    """Aggregate fold metrics with mean and sample standard deviation."""

    summary: dict[str, float | None] = {}
    for key in metric_keys:
        values = [
            float(metrics[key])
            for metrics in fold_metrics
            if metrics.get(key) is not None
        ]
        if not values:
            summary[f"{key}_mean"] = None
            summary[f"{key}_std"] = None
            continue
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return summary


def aggregate_confusion_matrices(
    fold_metrics: Sequence[dict[str, Any]],
) -> list[list[int]]:
    """Sum confusion matrices from multiple folds."""

    matrices = [
        np.asarray(metrics["confusion_matrix"], dtype=int)
        for metrics in fold_metrics
        if "confusion_matrix" in metrics
    ]
    if not matrices:
        return []
    return np.sum(matrices, axis=0).astype(int).tolist()


def summary_row_from_metrics(
    *,
    experiment_id: str,
    experiment_name: str,
    level: str,
    ensemble_strategy: str,
    svm_kernel: str,
    tasks: Sequence[int],
    n_features: int,
    n_images: int,
    n_subjects: int,
    summary: dict[str, float | None],
) -> dict[str, Any]:
    """Build a CSV-friendly summary row from aggregated metrics."""

    row: dict[str, Any] = {
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "level": level,
        "ensemble_strategy": ensemble_strategy,
        "svm_kernel": svm_kernel,
        "tasks": " ".join(str(task) for task in tasks),
        "n_features": n_features,
        "n_images": n_images,
        "n_subjects": n_subjects,
    }
    for key in SCALAR_METRIC_KEYS:
        row[f"{key}_mean"] = summary.get(f"{key}_mean")
        row[f"{key}_std"] = summary.get(f"{key}_std")
    return row


def _roc_auc_or_none(
    y_true: np.ndarray,
    y_probability: np.ndarray | None,
    *,
    labels: Sequence[str],
    probability_labels: Sequence[str] | None,
) -> float | None:
    if y_probability is None or probability_labels is None or len(labels) != 2:
        return None
    if y_probability.ndim != 2 or y_probability.shape[1] < 2:
        return None

    positive_label = "PD" if "PD" in labels else labels[-1]
    probability_labels_list = list(probability_labels)
    if positive_label not in probability_labels_list:
        return None

    positive_index = probability_labels_list.index(positive_label)
    binary_true = (y_true == positive_label).astype(int)
    if len(np.unique(binary_true)) < 2:
        return None

    try:
        return float(roc_auc_score(binary_true, y_probability[:, positive_index]))
    except ValueError:
        return None
