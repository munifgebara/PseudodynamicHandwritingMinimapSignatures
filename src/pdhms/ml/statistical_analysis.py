"""Statistical comparison helpers for paired OOF predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class PairedComparisonResult:
    """Result of a paired model comparison."""

    baseline_macro_f1: float
    candidate_macro_f1: float
    difference_macro_f1: float
    permutation_p_value: float | None
    mcnemar_p_value: float | None
    n_pairs: int
    note: str


def paired_permutation_test_macro_f1(
    y_true: Sequence[str],
    baseline_pred: Sequence[str],
    candidate_pred: Sequence[str],
    *,
    n_permutations: int = 2000,
    random_seed: int = 42,
) -> PairedComparisonResult:
    """Compare two paired prediction sets with a label-swap permutation test."""

    y_true_array = np.asarray(y_true)
    baseline_array = np.asarray(baseline_pred)
    candidate_array = np.asarray(candidate_pred)
    if not (len(y_true_array) == len(baseline_array) == len(candidate_array)):
        raise ValueError("Paired comparison inputs must have the same length.")
    if len(y_true_array) == 0:
        return PairedComparisonResult(0.0, 0.0, 0.0, None, None, 0, "No paired rows.")

    baseline_score = _macro_f1(y_true_array, baseline_array)
    candidate_score = _macro_f1(y_true_array, candidate_array)
    observed_diff = candidate_score - baseline_score

    rng = np.random.default_rng(random_seed)
    extreme_count = 0
    for _ in range(n_permutations):
        swap = rng.random(len(y_true_array)) < 0.5
        perm_baseline = baseline_array.copy()
        perm_candidate = candidate_array.copy()
        perm_baseline[swap], perm_candidate[swap] = (
            perm_candidate[swap],
            perm_baseline[swap],
        )
        diff = _macro_f1(y_true_array, perm_candidate) - _macro_f1(y_true_array, perm_baseline)
        if abs(diff) >= abs(observed_diff):
            extreme_count += 1

    p_value = (extreme_count + 1) / (n_permutations + 1)
    return PairedComparisonResult(
        baseline_macro_f1=baseline_score,
        candidate_macro_f1=candidate_score,
        difference_macro_f1=observed_diff,
        permutation_p_value=float(p_value),
        mcnemar_p_value=mcnemar_exact_p_value(
            y_true_array,
            baseline_array,
            candidate_array,
        ),
        n_pairs=int(len(y_true_array)),
        note="Permutation test swaps paired predictions within the same subject/split rows.",
    )


def mcnemar_exact_p_value(
    y_true: Sequence[str],
    baseline_pred: Sequence[str],
    candidate_pred: Sequence[str],
) -> float | None:
    """Compute a two-sided exact McNemar p-value for paired correctness."""

    y_true_array = np.asarray(y_true)
    baseline_correct = np.asarray(baseline_pred) == y_true_array
    candidate_correct = np.asarray(candidate_pred) == y_true_array
    b = int(np.sum(baseline_correct & ~candidate_correct))
    c = int(np.sum(~baseline_correct & candidate_correct))
    n = b + c
    if n == 0:
        return None
    tail = _binomial_half_cdf(n, min(b, c))
    return float(min(1.0, 2.0 * tail))


def comparison_to_dict(result: PairedComparisonResult) -> dict[str, object]:
    """Serialize a paired comparison result."""

    return {
        "baseline_macro_f1": result.baseline_macro_f1,
        "candidate_macro_f1": result.candidate_macro_f1,
        "difference_macro_f1": result.difference_macro_f1,
        "permutation_p_value": result.permutation_p_value,
        "mcnemar_p_value": result.mcnemar_p_value,
        "n_pairs": result.n_pairs,
        "note": result.note,
    }


def align_task_level_predictions(
    left_rows: Sequence[dict[str, object]],
    right_rows: Sequence[dict[str, object]],
) -> list[tuple[dict[str, object], dict[str, object]]]:
    """Align task-level predictions by repeat, fold, subject, and task."""

    return _align_predictions(
        left_rows,
        right_rows,
        keys=("repeat", "outer_fold", "subject_id", "task_id"),
    )


def align_subject_level_predictions(
    left_rows: Sequence[dict[str, object]],
    right_rows: Sequence[dict[str, object]],
) -> list[tuple[dict[str, object], dict[str, object]]]:
    """Align subject-level predictions by repeat, fold, and subject."""

    return _align_predictions(
        left_rows,
        right_rows,
        keys=("repeat", "outer_fold", "subject_id"),
    )


def paired_comparison_from_aligned(
    aligned_rows: Sequence[tuple[dict[str, object], dict[str, object]]],
    *,
    n_permutations: int = 2000,
    random_seed: int = 42,
) -> dict[str, object]:
    """Run paired comparison from already aligned row pairs."""

    if not aligned_rows:
        return {"status": "insufficient_data", "reason": "No aligned prediction pairs."}
    y_true_left = [str(left["y_true"]) for left, _ in aligned_rows]
    y_true_right = [str(right["y_true"]) for _, right in aligned_rows]
    if y_true_left != y_true_right:
        raise ValueError("Aligned prediction pairs have inconsistent y_true values.")
    result = paired_permutation_test_macro_f1(
        y_true_left,
        [str(right["y_pred"]) for _, right in aligned_rows],
        [str(left["y_pred"]) for left, _ in aligned_rows],
        n_permutations=n_permutations,
        random_seed=random_seed,
    )
    payload = comparison_to_dict(result)
    payload["status"] = "completed"
    return payload


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=["H", "PD"],
            average="macro",
            zero_division=0,
        )
    )


def _align_predictions(
    left_rows: Sequence[dict[str, object]],
    right_rows: Sequence[dict[str, object]],
    *,
    keys: Sequence[str],
) -> list[tuple[dict[str, object], dict[str, object]]]:
    right_by_key = {}
    for row in right_rows:
        missing = [key for key in keys if key not in row]
        if missing:
            raise ValueError(f"Right prediction row missing alignment keys {missing}: {row}")
        right_by_key[tuple(row[key] for key in keys)] = row

    aligned = []
    for row in left_rows:
        missing = [key for key in keys if key not in row]
        if missing:
            raise ValueError(f"Left prediction row missing alignment keys {missing}: {row}")
        key = tuple(row[item] for item in keys)
        if key in right_by_key:
            aligned.append((row, right_by_key[key]))
    return aligned


def _binomial_probability(n: int, k: int, p: float) -> float:
    from math import comb

    return comb(n, k) * (p**k) * ((1 - p) ** (n - k))


def _binomial_half_cdf(n: int, max_k: int) -> float:
    """Compute P[X <= max_k] for X~Binomial(n, 0.5) without integer overflow."""

    from math import exp, fsum, lgamma, log

    if max_k < 0:
        return 0.0
    if max_k >= n:
        return 1.0
    log_half = log(0.5)
    log_probs = [
        lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + n * log_half
        for k in range(max_k + 1)
    ]
    max_log = max(log_probs)
    return float(exp(max_log) * fsum(exp(value - max_log) for value in log_probs))
