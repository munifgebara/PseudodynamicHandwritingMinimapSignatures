from __future__ import annotations

from pdhms.ml.grouped_subject_statistics import exact_mcnemar_pvalue, paired_difference_ci


def test_statistics_use_one_paired_prediction_per_subject() -> None:
    y_true = ["H", "H", "PD", "PD"]
    cnn = ["H", "PD", "PD", "PD"]
    baseline = ["H", "H", "H", "PD"]
    ci = paired_difference_ci(y_true, cnn, baseline, metric="macro_f1", n_bootstrap=50, seed=42)
    assert ci.ci_low <= ci.estimate <= ci.ci_high
    assert 0.0 <= exact_mcnemar_pvalue(y_true, cnn, baseline) <= 1.0
