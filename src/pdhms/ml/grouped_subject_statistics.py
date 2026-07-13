"""Subject-grouped statistics for Minimap V2 baseline comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class ConfidenceInterval:
    """Point estimate and percentile bootstrap interval."""

    estimate: float
    ci_low: float
    ci_high: float


def binary_predictions(probabilities: Sequence[float], threshold: float = 0.5) -> np.ndarray:
    """Convert PD probabilities into H/PD labels."""

    return np.where(np.asarray(probabilities, dtype=float) >= threshold, "PD", "H")


def subject_bootstrap_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    probabilities: Sequence[float] | None = None,
    metric: str = "macro_f1",
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Bootstrap a metric using one row per subject."""

    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    probability_array = None if probabilities is None else np.asarray(probabilities, dtype=float)
    metric_fn = _metric_function(metric)
    estimate = metric_fn(y_true_array, y_pred_array, probability_array)

    rng = np.random.default_rng(seed)
    n_subjects = len(y_true_array)
    values: list[float] = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_subjects, size=n_subjects)
        sampled_prob = None if probability_array is None else probability_array[indices]
        values.append(metric_fn(y_true_array[indices], y_pred_array[indices], sampled_prob))

    value_array = np.asarray(values, dtype=float)
    value_array = value_array[np.isfinite(value_array)]
    if value_array.size == 0:
        value_array = np.asarray([estimate], dtype=float)
    return ConfidenceInterval(
        estimate=float(estimate),
        ci_low=float(np.percentile(value_array, 2.5)),
        ci_high=float(np.percentile(value_array, 97.5)),
    )


def paired_difference_ci(
    y_true: Sequence[str],
    y_pred_a: Sequence[str],
    y_pred_b: Sequence[str],
    *,
    probabilities_a: Sequence[float] | None = None,
    probabilities_b: Sequence[float] | None = None,
    metric: str = "macro_f1",
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Bootstrap paired metric difference A - B by subject."""

    y_true_array = np.asarray(y_true)
    pred_a = np.asarray(y_pred_a)
    pred_b = np.asarray(y_pred_b)
    prob_a = None if probabilities_a is None else np.asarray(probabilities_a, dtype=float)
    prob_b = None if probabilities_b is None else np.asarray(probabilities_b, dtype=float)
    metric_fn = _metric_function(metric)
    estimate = metric_fn(y_true_array, pred_a, prob_a) - metric_fn(y_true_array, pred_b, prob_b)

    rng = np.random.default_rng(seed)
    n_subjects = len(y_true_array)
    values: list[float] = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_subjects, size=n_subjects)
        sample_prob_a = None if prob_a is None else prob_a[indices]
        sample_prob_b = None if prob_b is None else prob_b[indices]
        values.append(
            metric_fn(y_true_array[indices], pred_a[indices], sample_prob_a)
            - metric_fn(y_true_array[indices], pred_b[indices], sample_prob_b)
        )
    value_array = np.asarray(values, dtype=float)
    value_array = value_array[np.isfinite(value_array)]
    if value_array.size == 0:
        value_array = np.asarray([estimate], dtype=float)
    return ConfidenceInterval(
        estimate=float(estimate),
        ci_low=float(np.percentile(value_array, 2.5)),
        ci_high=float(np.percentile(value_array, 97.5)),
    )


def paired_permutation_test(
    y_true: Sequence[str],
    y_pred_a: Sequence[str],
    y_pred_b: Sequence[str],
    *,
    metric: str = "macro_f1",
    n_permutations: int = 5000,
    seed: int = 42,
) -> float:
    """Paired permutation test over subject-level predictions."""

    y_true_array = np.asarray(y_true)
    pred_a = np.asarray(y_pred_a)
    pred_b = np.asarray(y_pred_b)
    metric_fn = _metric_function(metric)
    observed = metric_fn(y_true_array, pred_a, None) - metric_fn(y_true_array, pred_b, None)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_permutations):
        swap = rng.random(len(y_true_array)) < 0.5
        perm_a = pred_a.copy()
        perm_b = pred_b.copy()
        perm_a[swap], perm_b[swap] = pred_b[swap], pred_a[swap]
        diff = metric_fn(y_true_array, perm_a, None) - metric_fn(y_true_array, perm_b, None)
        if abs(diff) >= abs(observed):
            extreme += 1
    return float((extreme + 1) / (n_permutations + 1))


def exact_mcnemar_pvalue(
    y_true: Sequence[str],
    y_pred_a: Sequence[str],
    y_pred_b: Sequence[str],
) -> float:
    """Compute exact McNemar p-value for paired subject predictions."""

    truth = np.asarray(y_true)
    correct_a = np.asarray(y_pred_a) == truth
    correct_b = np.asarray(y_pred_b) == truth
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    discordant = b + c
    if discordant == 0:
        return 1.0
    return float(binomtest(min(b, c), discordant, p=0.5, alternative="two-sided").pvalue)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in original order."""

    p_array = np.asarray(p_values, dtype=float)
    order = np.argsort(p_array)
    adjusted = np.empty_like(p_array)
    running_max = 0.0
    m = len(p_array)
    for rank, index in enumerate(order):
        value = min((m - rank) * p_array[index], 1.0)
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted.tolist()


def _metric_function(metric: str) -> Callable[[np.ndarray, np.ndarray, np.ndarray | None], float]:
    if metric == "macro_f1":
        return lambda y, pred, prob: float(f1_score(y, pred, labels=["H", "PD"], average="macro", zero_division=0))
    if metric == "balanced_accuracy":
        return lambda y, pred, prob: float(balanced_accuracy_score(y, pred))
    if metric == "mcc":
        return lambda y, pred, prob: float(matthews_corrcoef(y, pred))
    if metric == "roc_auc":
        return _roc_auc
    if metric == "pr_auc":
        return _pr_auc
    if metric == "pd_recall":
        return lambda y, pred, prob: float(recall_score(y, pred, labels=["PD"], average="macro", zero_division=0))
    if metric == "h_recall":
        return lambda y, pred, prob: float(recall_score(y, pred, labels=["H"], average="macro", zero_division=0))
    raise ValueError(f"Unsupported metric: {metric}")


def _roc_auc(y_true: np.ndarray, y_pred: np.ndarray, probability: np.ndarray | None) -> float:
    if probability is None or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score((y_true == "PD").astype(int), probability))


def _pr_auc(y_true: np.ndarray, y_pred: np.ndarray, probability: np.ndarray | None) -> float:
    if probability is None or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score((y_true == "PD").astype(int), probability))
