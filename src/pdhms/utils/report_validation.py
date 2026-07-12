"""Validation helpers for corrected experiment results and reports."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Sequence


class ResultStatus(str, Enum):
    """Allowed status values for corrected experiment rows."""

    COMPLETED = "completed"
    NOT_RUN = "not_run"
    FAILED = "failed"
    INSUFFICIENT_DATA = "insufficient_data"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


METRIC_FIELDS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "pd_recall",
    "h_recall",
    "mcc",
    "roc_auc",
)


@dataclass(frozen=True)
class CorrectedResultRow:
    """A validated experiment row with explicit status."""

    experiment_id: str
    level: str
    status: ResultStatus
    metrics: dict[str, float | None]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a CSV/JSON-friendly row."""

        row = {
            "experiment_id": self.experiment_id,
            "level": self.level,
            "status": self.status.value,
            **self.metadata,
        }
        row.update(self.metrics)
        return row


def completed_metric(value: float | None, *, status: ResultStatus) -> float | None:
    """Return a metric only when the experiment completed."""

    if status != ResultStatus.COMPLETED:
        return None
    return value


def validate_result_rows(rows: Sequence[dict[str, Any]]) -> None:
    """Validate corrected rows before writing reports."""

    for row in rows:
        status = ResultStatus(row["status"])
        for metric in METRIC_FIELDS:
            value = row.get(metric)
            if status != ResultStatus.COMPLETED and value not in {None, ""}:
                raise ValueError(
                    f"Metric {metric} must be null/empty when status={status.value}: {row}"
                )
            if status == ResultStatus.COMPLETED and value == 0:
                if not row.get("confusion_matrix"):
                    raise ValueError(
                        f"Zero metric for completed row requires supporting confusion matrix: {row}"
                    )


def rank_completed_rows(
    rows: Iterable[dict[str, Any]],
    *,
    metric: str = "macro_f1",
) -> list[dict[str, Any]]:
    """Rank only completed rows with non-null metrics."""

    eligible = [
        row
        for row in rows
        if row.get("status") == ResultStatus.COMPLETED.value and row.get(metric) is not None
    ]
    return sorted(eligible, key=lambda row: float(row.get(metric) or 0.0), reverse=True)


def markdown_value(value: Any) -> str:
    """Render corrected report values with N/A for unavailable metrics."""

    if value is None or value == "":
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def assert_report_not_raw_dump(markdown: str) -> None:
    """Reject reports that are only Python list/dict dumps."""

    stripped = markdown.strip()
    if stripped.startswith("[{") or stripped.startswith("{'") or stripped.startswith("["):
        raise ValueError("Report appears to be a raw Python dump instead of Markdown.")
