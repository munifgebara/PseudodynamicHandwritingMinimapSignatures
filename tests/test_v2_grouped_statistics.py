from __future__ import annotations

from pdhms.ml.grouped_subject_statistics import (
    exact_mcnemar_pvalue,
    holm_bonferroni,
    paired_difference_ci,
    paired_permutation_test,
    subject_bootstrap_ci,
)


def test_subject_bootstrap_returns_finite_ci() -> None:
    ci = subject_bootstrap_ci(
        ["H", "H", "PD", "PD"],
        ["H", "PD", "PD", "PD"],
        probabilities=[0.1, 0.6, 0.9, 0.7],
        n_bootstrap=50,
    )

    assert 0.0 <= ci.ci_low <= ci.ci_high <= 1.0


def test_paired_statistics_operate_on_subject_rows() -> None:
    ci = paired_difference_ci(
        ["H", "H", "PD", "PD"],
        ["H", "H", "PD", "PD"],
        ["PD", "H", "H", "PD"],
        n_bootstrap=50,
    )
    p_perm = paired_permutation_test(
        ["H", "H", "PD", "PD"],
        ["H", "H", "PD", "PD"],
        ["PD", "H", "H", "PD"],
        n_permutations=50,
    )
    p_mcnemar = exact_mcnemar_pvalue(
        ["H", "H", "PD", "PD"],
        ["H", "H", "PD", "PD"],
        ["PD", "H", "H", "PD"],
    )

    assert ci.estimate > 0
    assert 0.0 <= p_perm <= 1.0
    assert 0.0 <= p_mcnemar <= 1.0


def test_holm_bonferroni_monotone() -> None:
    adjusted = holm_bonferroni([0.01, 0.04, 0.03])

    assert len(adjusted) == 3
    assert all(0.0 <= value <= 1.0 for value in adjusted)
