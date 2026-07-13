from __future__ import annotations

from pdhms.ml.grouped_subject_statistics import subject_bootstrap_ci


def test_bootstrap_re_samples_subject_rows_for_required_metrics() -> None:
    for metric in ("macro_f1", "balanced_accuracy", "pd_recall", "h_recall", "mcc", "roc_auc", "pr_auc"):
        ci = subject_bootstrap_ci(
            ["H", "H", "PD", "PD"],
            ["H", "PD", "PD", "PD"],
            probabilities=[0.1, 0.6, 0.9, 0.8],
            metric=metric,
            n_bootstrap=50,
            seed=42,
        )

        assert ci.ci_low <= ci.estimate <= ci.ci_high
