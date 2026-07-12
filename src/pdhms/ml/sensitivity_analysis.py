"""Sensitivity analysis for excluding minimaps linked to invalid `.svc` files."""

from __future__ import annotations

from typing import Any, Sequence

from pdhms.ml.evaluation import compute_extended_binary_metrics


def filter_invalid_subject_tasks(
    rows: Sequence[dict[str, Any]],
    invalid_pairs: set[tuple[str, int]],
) -> list[dict[str, Any]]:
    """Drop task-level rows linked to invalid subject/task pairs."""

    filtered = []
    for row in rows:
        task_id = row.get("task_id")
        if task_id in {"", None}:
            filtered.append(row)
            continue
        if (str(row["subject_id"]), int(task_id)) in invalid_pairs:
            continue
        filtered.append(row)
    return filtered


def sensitivity_metrics(
    all_rows: Sequence[dict[str, Any]],
    filtered_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute side-by-side metrics for all versus filtered rows."""

    scenarios = [("all_files", all_rows), ("exclude_invalid_svc", filtered_rows)]
    output = []
    for name, rows in scenarios:
        if not rows:
            output.append(
                {
                    "scenario": name,
                    "status": "insufficient_data",
                    "n_predictions": 0,
                    "accuracy": None,
                    "balanced_accuracy": None,
                    "macro_f1": None,
                    "pd_recall": None,
                    "h_recall": None,
                    "mcc": None,
                    "roc_auc": None,
                }
            )
            continue
        metrics = compute_extended_binary_metrics(
            [row["y_true"] for row in rows],
            [row["y_pred"] for row in rows],
            probability_pd=[float(row["probability_pd"]) for row in rows],
        )
        output.append(
            {
                "scenario": name,
                "status": "completed",
                "n_predictions": len(rows),
                **{
                    key: metrics.get(key)
                    for key in (
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                        "pd_recall",
                        "h_recall",
                        "mcc",
                        "roc_auc",
                    )
                },
            }
        )
    removed = len(all_rows) - len(filtered_rows)
    for row in output:
        row["removed_predictions"] = removed
    return output
