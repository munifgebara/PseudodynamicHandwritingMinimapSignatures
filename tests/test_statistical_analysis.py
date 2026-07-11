from pdhms.ml.statistical_analysis import (
    mcnemar_exact_p_value,
    paired_permutation_test_macro_f1,
)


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
