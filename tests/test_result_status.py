import pytest

from pdhms.utils.report_validation import ResultStatus, rank_completed_rows, validate_result_rows


def test_not_run_metric_is_null_not_zero() -> None:
    validate_result_rows(
        [
            {
                "experiment_id": "x",
                "level": "task",
                "status": ResultStatus.NOT_RUN.value,
                "macro_f1": None,
            }
        ]
    )


def test_not_run_metric_zero_is_rejected() -> None:
    with pytest.raises(ValueError):
        validate_result_rows(
            [
                {
                    "experiment_id": "x",
                    "level": "task",
                    "status": ResultStatus.NOT_RUN.value,
                    "macro_f1": 0.0,
                }
            ]
        )


def test_failed_rows_do_not_enter_ranking() -> None:
    rows = [
        {"experiment_id": "failed", "status": "failed", "macro_f1": None},
        {"experiment_id": "ok", "status": "completed", "macro_f1": 0.4},
    ]

    ranked = rank_completed_rows(rows)

    assert [row["experiment_id"] for row in ranked] == ["ok"]
