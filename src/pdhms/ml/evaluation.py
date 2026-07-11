"""Evaluation helpers for classification experiments."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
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

EXTENDED_SCALAR_METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "pd_recall",
    "h_recall",
    "specificity",
    "mcc",
    "roc_auc",
    "pr_auc",
    "brier_score",
    "log_loss",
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


def compute_extended_binary_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] = ("H", "PD"),
    probability_pd: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute extended binary metrics used by the V2 study."""

    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    label_list = list(labels)
    matrix = confusion_matrix(y_true_array, y_pred_array, labels=label_list)
    h_index = label_list.index("H") if "H" in label_list else 0
    pd_index = label_list.index("PD") if "PD" in label_list else len(label_list) - 1

    h_support = matrix[h_index, :].sum()
    pd_support = matrix[pd_index, :].sum()
    h_recall = float(matrix[h_index, h_index] / h_support) if h_support else 0.0
    pd_recall = float(matrix[pd_index, pd_index] / pd_support) if pd_support else 0.0
    probability_array = None if probability_pd is None else np.asarray(probability_pd, dtype=float)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_array, y_pred_array)),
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
        "pd_recall": pd_recall,
        "h_recall": h_recall,
        "specificity": h_recall,
        "mcc": float(matthews_corrcoef(y_true_array, y_pred_array))
        if len(set(y_pred_array)) > 1 or len(set(y_true_array)) > 1
        else 0.0,
        "confusion_matrix": matrix.tolist(),
    }

    metrics.update(_probability_metrics(y_true_array, probability_array, label_list))
    return metrics


def summarize_metric_distribution(
    metric_rows: Sequence[dict[str, Any]],
    *,
    metric_keys: Iterable[str] = EXTENDED_SCALAR_METRIC_KEYS,
) -> dict[str, dict[str, float | None]]:
    """Summarize metric rows with mean, std, median, and 95% percentile CI."""

    summary: dict[str, dict[str, float | None]] = {}
    for key in metric_keys:
        values = [
            float(row[key])
            for row in metric_rows
            if row.get(key) is not None and np.isfinite(float(row[key]))
        ]
        if not values:
            summary[key] = {"mean": None, "std": None, "median": None, "ci95_low": None, "ci95_high": None}
            continue
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "median": float(np.median(values)),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
        }
    return summary


def bootstrap_metric_ci_by_subject(
    prediction_rows: Sequence[dict[str, Any]],
    *,
    metric_name: str = "macro_f1",
    n_bootstrap: int = 500,
    random_seed: int = 42,
) -> tuple[float | None, float | None]:
    """Estimate a subject-level bootstrap CI for one metric."""

    if not prediction_rows:
        return None, None
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in prediction_rows:
        grouped.setdefault(str(row["subject_id"]), []).append(row)

    subjects = sorted(grouped)
    if not subjects:
        return None, None
    rng = np.random.default_rng(random_seed)
    values: list[float] = []
    for _ in range(n_bootstrap):
        sampled_rows: list[dict[str, Any]] = []
        sampled_subjects = rng.choice(subjects, size=len(subjects), replace=True)
        for subject_id in sampled_subjects:
            sampled_rows.extend(grouped[str(subject_id)])
        metrics = compute_extended_binary_metrics(
            [row["y_true"] for row in sampled_rows],
            [row["y_pred"] for row in sampled_rows],
            probability_pd=[float(row["probability_pd"]) for row in sampled_rows]
            if all(row.get("probability_pd") not in {None, ""} for row in sampled_rows)
            else None,
        )
        if metrics.get(metric_name) is not None:
            values.append(float(metrics[metric_name]))
    if not values:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _probability_metrics(
    y_true: np.ndarray,
    probability_pd: np.ndarray | None,
    labels: Sequence[str],
) -> dict[str, float | None]:
    if probability_pd is None or probability_pd.size == 0:
        return {"roc_auc": None, "pr_auc": None, "brier_score": None, "log_loss": None}
    clipped = np.clip(probability_pd.astype(float), 1e-8, 1.0 - 1e-8)
    binary_true = (y_true == "PD").astype(int)
    if len(np.unique(binary_true)) < 2:
        roc_auc = None
        pr_auc = None
    else:
        roc_auc = float(roc_auc_score(binary_true, clipped))
        pr_auc = float(average_precision_score(binary_true, clipped))
    probabilities = np.column_stack([1.0 - clipped, clipped])
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": float(brier_score_loss(binary_true, clipped)),
        "log_loss": float(log_loss(binary_true, probabilities, labels=[0, 1])),
    }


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
