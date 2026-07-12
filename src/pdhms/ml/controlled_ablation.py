"""Controlled ablation utilities for corrected V2 experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from pdhms.utils.report_validation import ResultStatus


@dataclass(frozen=True)
class AblationSpec:
    """One controlled ablation row specification."""

    experiment_id: str
    level: str
    descriptor: str
    classifier: str
    normalization: str
    foreground_mask: bool
    modeling: str
    fusion: str
    changed_factor: str


def task_descriptor_ablation_specs() -> tuple[AblationSpec, ...]:
    """Return controlled task-level descriptor ablation specs."""

    return (
        AblationSpec("T0", "task", "grayscale", "logistic_regression", "l1", False, "task_specific", "none", "reference"),
        AblationSpec("T1", "task", "rgb_channel", "logistic_regression", "l1", False, "task_specific", "none", "descriptor"),
        AblationSpec("T2", "task", "rgb_multiscale", "logistic_regression", "l1", False, "task_specific", "none", "descriptor"),
        AblationSpec("T3", "task", "rgb_multiscale", "logistic_regression", "hellinger", False, "task_specific", "none", "normalization"),
        AblationSpec("T4", "task", "rgb_multiscale", "logistic_regression", "l1", True, "task_specific", "none", "foreground_mask"),
        AblationSpec("T5", "task", "rgb_multiscale", "logistic_regression", "hellinger", True, "task_specific", "none", "normalization+foreground"),
    )


def modeling_ablation_specs() -> tuple[AblationSpec, ...]:
    """Return shared-model versus task-specific ablation specs."""

    return (
        AblationSpec("M0", "task", "rgb_multiscale", "logistic_regression", "l1", False, "shared", "none", "reference"),
        AblationSpec("M1", "task", "rgb_multiscale", "logistic_regression", "l1", False, "task_specific", "none", "modeling"),
    )


def fusion_ablation_specs() -> tuple[AblationSpec, ...]:
    """Return subject-level fusion ablation specs."""

    return (
        AblationSpec("S0", "subject", "rgb_multiscale", "logistic_regression", "l1", False, "task_specific", "majority", "reference"),
        AblationSpec("S1", "subject", "rgb_multiscale", "logistic_regression", "l1", False, "task_specific", "probability_average", "fusion"),
        AblationSpec("S2", "subject", "rgb_multiscale", "logistic_regression", "l1", False, "task_specific", "top3_probability", "task_selection"),
        AblationSpec("S3", "subject", "rgb_multiscale", "logistic_regression", "l1", False, "task_specific", "top3_reliability_weighted", "weighting"),
        AblationSpec("S4", "subject", "rgb_multiscale", "logistic_regression", "l1", False, "task_specific", "stacking", "meta_model"),
    )


def unavailable_row(spec: AblationSpec, *, reason: str) -> dict[str, Any]:
    """Return a non-completed ablation row with null metrics."""

    return {
        "experiment_id": spec.experiment_id,
        "level": spec.level,
        "descriptor": spec.descriptor,
        "classifier": spec.classifier,
        "normalization": spec.normalization,
        "foreground_mask": spec.foreground_mask,
        "modeling": spec.modeling,
        "fusion": spec.fusion,
        "changed_factor": spec.changed_factor,
        "status": ResultStatus.UNAVAILABLE.value,
        "reason": reason,
        "accuracy": None,
        "balanced_accuracy": None,
        "macro_f1": None,
        "weighted_f1": None,
        "pd_recall": None,
        "h_recall": None,
        "mcc": None,
        "roc_auc": None,
    }


def assert_single_level(rows: Sequence[dict[str, Any]], expected_level: str) -> None:
    """Ensure one ablation table does not mix task and subject levels."""

    levels = {row.get("level") for row in rows}
    if levels != {expected_level}:
        raise ValueError(f"Ablation table expected level {expected_level}, got {levels}.")


def csv_metric_value(value: float | None) -> float | str:
    """Represent unavailable metrics as blank CSV values, not zero."""

    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return float(value)
