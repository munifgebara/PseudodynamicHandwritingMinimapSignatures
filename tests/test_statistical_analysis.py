from pdhms.ml.statistical_analysis import (
    align_subject_level_predictions,
    align_task_level_predictions,
    mcnemar_exact_p_value,
    paired_comparison_from_aligned,
    paired_permutation_test_macro_f1,
)
import pytest


def test_paired_permutation_outputs_finite_difference() -> None:
    result = paired_permutation_test_macro_f1(
        ["H", "PD", "H", "PD"],
        ["H", "H", "H", "PD"],
        ["H", "PD", "H", "PD"],
        n_permutations=20,
        random_seed=1,
    )

    assert result.n_pairs == 4
    assert result.difference_macro_f1 >= 0


def test_mcnemar_returns_probability_or_none() -> None:
    p_value = mcnemar_exact_p_value(
        ["H", "PD", "H", "PD"],
        ["H", "H", "H", "H"],
        ["H", "PD", "H", "PD"],
    )

    assert p_value is None or 0.0 <= p_value <= 1.0


def test_mcnemar_handles_large_paired_outputs_without_overflow() -> None:
    y_true = ["H", "PD"] * 5000
    baseline = ["H", "H"] * 5000
    candidate = ["H", "PD"] * 5000

    p_value = mcnemar_exact_p_value(y_true, baseline, candidate)

    assert p_value is not None
    assert 0.0 <= p_value <= 1.0


def test_task_level_alignment_requires_subject_and_task() -> None:
    left = [{"repeat": 1, "outer_fold": 1, "subject_id": "00001", "y_true": "H", "y_pred": "H"}]
    right = [{"repeat": 1, "outer_fold": 1, "subject_id": "00001", "task_id": 2, "y_true": "H", "y_pred": "PD"}]

    with pytest.raises(ValueError):
        align_task_level_predictions(left, right)


def test_subject_level_alignment_requires_subject() -> None:
    left = [{"repeat": 1, "outer_fold": 1, "y_true": "H", "y_pred": "H"}]
    right = [{"repeat": 1, "outer_fold": 1, "subject_id": "00001", "y_true": "H", "y_pred": "PD"}]

    with pytest.raises(ValueError):
        align_subject_level_predictions(left, right)


def test_paired_comparison_rejects_inconsistent_labels() -> None:
    aligned = [
        (
            {"y_true": "H", "y_pred": "H"},
            {"y_true": "PD", "y_pred": "PD"},
        )
    ]

    with pytest.raises(ValueError):
        paired_comparison_from_aligned(aligned)
